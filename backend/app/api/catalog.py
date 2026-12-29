"""Catalog, dataset ingestion, SKU lifecycle, and incremental onboarding endpoints."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.config import DATASETS_DIR, UPLOADS_DIR
from app.db.database import get_db
from app.db.models import Checkpoint, DatasetRecord, SkuClass
from app.ml.data_pipeline import IncrementalDatasetManifest, build_incremental_manifest
from app.services.trainer_service import onboard_new_sku_stage


router = APIRouter(prefix="/catalog", tags=["catalog"])


class RegisterDatasetRequest(BaseModel):
    name: str
    root_dir: str
    version: str = "1.0"
    license_name: str = "Academic / CC-BY"
    input_format: str = "isolated product images"
    seed: int = 42
    initial_classes: Optional[int] = None
    classes_per_stage: Optional[int] = None
    num_stages: int = 5
    max_classes: Optional[int] = None
    image_size: int = 224


def register_manifest_in_db(db: Session, manifest: IncrementalDatasetManifest, manifest_path: Path) -> DatasetRecord:
    existing = db.query(DatasetRecord).filter(DatasetRecord.name == manifest.dataset_name).first()
    if existing is not None:
        db.delete(existing)
        db.flush()

    ds_row = DatasetRecord(
        name=manifest.dataset_name,
        version=manifest.version,
        license_name=manifest.license_name,
        input_format=manifest.input_format,
        num_classes=manifest.num_classes,
        total_images=manifest.total_images,
        root_dir=manifest.root_dir,
        manifest_path=str(manifest_path),
    )
    db.add(ds_row)
    db.flush()

    for stage in manifest.stages:
        for cname in stage.class_names:
            cidx = stage.class_to_idx[cname]
            count = sum(1 for r in (stage.train_records + stage.val_records + stage.test_records) if r.class_idx == cidx)
            db.add(
                SkuClass(
                    dataset_id=ds_row.id,
                    sku_code=f"SKU-{cidx:04d}",
                    label=cname,
                    class_idx=cidx,
                    stage_introduced=stage.stage_idx,
                    sample_count=count,
                    status="active",
                )
            )
    db.commit()
    db.refresh(ds_row)
    return ds_row


@router.get("/datasets")
def list_datasets(db: Session = Depends(get_db)) -> list[dict]:
    rows = db.query(DatasetRecord).order_by(DatasetRecord.id.desc()).all()
    return [
        {
            "id": r.id,
            "name": r.name,
            "version": r.version,
            "license_name": r.license_name,
            "input_format": r.input_format,
            "num_classes": r.num_classes,
            "total_images": r.total_images,
            "manifest_path": r.manifest_path,
        }
        for r in rows
    ]


@router.post("/datasets/register")
def register_dataset(req: RegisterDatasetRequest, db: Session = Depends(get_db)) -> dict:
    root = Path(req.root_dir)
    if not root.exists():
        raise HTTPException(status_code=404, detail=f"Dataset directory not found: {root}")

    manifest = build_incremental_manifest(
        root_dir=root,
        dataset_name=req.name,
        version=req.version,
        license_name=req.license_name,
        input_format=req.input_format,
        image_size=req.image_size,
        seed=req.seed,
        initial_classes=req.initial_classes,
        classes_per_stage=req.classes_per_stage,
        num_stages=req.num_stages,
        max_classes=req.max_classes,
    )
    manifest_path = DATASETS_DIR / f"{req.name}_manifest.json"
    manifest.save(manifest_path)
    ds_row = register_manifest_in_db(db, manifest, manifest_path)
    return {"dataset_id": ds_row.id, "num_classes": ds_row.num_classes, "stages": len(manifest.stages)}


@router.get("/skus")
def list_skus(dataset_id: Optional[int] = None, db: Session = Depends(get_db)) -> list[dict]:
    q = db.query(SkuClass)
    if dataset_id is not None:
        q = q.filter(SkuClass.dataset_id == dataset_id)
    rows = q.order_by(SkuClass.stage_introduced.asc(), SkuClass.class_idx.asc()).all()
    return [
        {
            "id": r.id,
            "dataset_id": r.dataset_id,
            "sku_code": r.sku_code,
            "label": r.label,
            "class_idx": r.class_idx,
            "stage_introduced": r.stage_introduced,
            "sample_count": r.sample_count,
            "status": r.status,
        }
        for r in rows
    ]


@router.patch("/skus/{sku_id}/status")
def toggle_sku_status(sku_id: int, status: str, db: Session = Depends(get_db)) -> dict:
    if status not in ("active", "retired"):
        raise HTTPException(status_code=400, detail="status must be 'active' or 'retired'")
    sku = db.get(SkuClass, sku_id)
    if sku is None:
        raise HTTPException(status_code=404, detail="SKU not found")
    sku.status = status
    db.commit()
    return {"id": sku.id, "label": sku.label, "status": sku.status}


@router.post("/onboard")
async def onboard_sku(
    sku_label: str = Form(...),
    checkpoint_id: Optional[int] = Form(None),
    lambda_ewc: float = Form(50.0),
    epochs: int = Form(6),
    files: list[UploadFile] = File(...),
    db: Session = Depends(get_db),
) -> dict:
    """Upload images for a new SKU and perform a live EWC incremental model update."""
    ckpt = (
        db.get(Checkpoint, checkpoint_id)
        if checkpoint_id is not None
        else db.query(Checkpoint).filter(Checkpoint.is_active.is_(True)).first()
    )
    if ckpt is None:
        raise HTTPException(status_code=404, detail="No active checkpoint available for onboarding.")
    if len(files) < 3:
        raise HTTPException(status_code=400, detail="Upload at least 3 images to onboard a new SKU.")

    safe_label = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in sku_label.strip())
    if not safe_label:
        raise HTTPException(status_code=400, detail="Invalid SKU label.")

    target_dir = UPLOADS_DIR / "onboard" / safe_label
    target_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: list[Path] = []
    for idx, f in enumerate(files):
        ext = Path(f.filename or f"img_{idx}.jpg").suffix or ".jpg"
        dest = target_dir / f"{idx:03d}{ext}"
        dest.write_bytes(await f.read())
        saved_paths.append(dest)

    try:
        res = onboard_new_sku_stage(
            db=db,
            checkpoint=ckpt,
            new_class_images={safe_label: saved_paths},
            lambda_ewc=lambda_ewc,
            epochs=epochs,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return res
