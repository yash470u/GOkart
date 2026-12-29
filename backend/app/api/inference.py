"""Live SKU prediction, OOD rejection, and side-by-side comparison endpoints."""

from __future__ import annotations

from typing import Optional

import json

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from sqlalchemy.orm import Session

from app.config import STORAGE_DIR
from app.db.database import get_db
from app.db.models import Checkpoint, PredictionLog
from app.services.detector_crop import crop_regions_from_image
from app.services.inference_service import predict_image_bytes


router = APIRouter(prefix="/predict", tags=["inference"])


def _predict_or_404(**kwargs) -> dict:
    try:
        return predict_image_bytes(**kwargs)
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=404,
            detail=f"{exc}. This checkpoint's weights may not be included in a lightweight deployment.",
        ) from exc


@router.get("/samples")
def list_demo_samples() -> list[dict]:
    """List curated grocery test sample images available for instant scanner testing."""
    samples_dir = STORAGE_DIR / "demo_samples"
    if not samples_dir.exists():
        return []
    out = []
    for p in sorted(samples_dir.iterdir()):
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
            out.append({"filename": p.name, "url": f"/demo-samples/{p.name}"})
    return out


@router.post("")
async def predict_product(
    file: UploadFile = File(...),
    checkpoint_id: Optional[int] = Form(None),
    compare_checkpoint_id: Optional[int] = Form(None),
    top_k: int = Form(5),
    ood_threshold: Optional[float] = Form(None),
    db: Session = Depends(get_db),
) -> dict:
    """Classify an uploaded grocery image using the active checkpoint (and optional comparison checkpoint)."""
    primary = (
        db.get(Checkpoint, checkpoint_id)
        if checkpoint_id is not None
        else db.query(Checkpoint).filter(Checkpoint.is_active.is_(True)).first()
    )
    if primary is None:
        raise HTTPException(
            status_code=404,
            detail="No active trained checkpoint found. Train or activate a checkpoint first.",
        )

    img_bytes = await file.read()
    filename = file.filename or "upload.jpg"
    primary_res = _predict_or_404(
        db=db,
        checkpoint=primary,
        image_bytes=img_bytes,
        image_name=filename,
        top_k=top_k,
        ood_threshold=ood_threshold,
        log_prediction=True,
    )

    comparison_res = None
    if compare_checkpoint_id is not None:
        cmp_ckpt = db.get(Checkpoint, compare_checkpoint_id)
        if cmp_ckpt is None:
            raise HTTPException(status_code=404, detail="Comparison checkpoint not found")
        comparison_res = _predict_or_404(
            db=db,
            checkpoint=cmp_ckpt,
            image_bytes=img_bytes,
            image_name=filename,
            top_k=top_k,
            ood_threshold=ood_threshold,
            log_prediction=False,
        )

    return {"primary": primary_res, "comparison": comparison_res}


@router.post("/scene-crops")
async def predict_scene_crops(
    file: UploadFile = File(...),
    checkpoint_id: Optional[int] = Form(None),
    boxes_json: Optional[str] = Form(None),
    top_k: int = Form(3),
    ood_threshold: Optional[float] = Form(None),
    db: Session = Depends(get_db),
) -> dict:
    """Decoupled shelf/checkout multi-crop classification (Section III-C)."""
    ckpt = (
        db.get(Checkpoint, checkpoint_id)
        if checkpoint_id is not None
        else db.query(Checkpoint).filter(Checkpoint.is_active.is_(True)).first()
    )
    if ckpt is None:
        raise HTTPException(status_code=404, detail="No active trained checkpoint found.")

    boxes = json.loads(boxes_json) if boxes_json else None
    img_bytes = await file.read()
    regions = crop_regions_from_image(img_bytes, boxes=boxes, normalized=True)

    results = []
    for meta, crop_bytes in regions:
        pred = _predict_or_404(
            db=db,
            checkpoint=ckpt,
            image_bytes=crop_bytes,
            image_name=f"{file.filename or 'scene'}#{meta['crop_idx']}",
            top_k=top_k,
            ood_threshold=ood_threshold,
            log_prediction=False,
        )
        results.append({"crop": meta, "prediction": pred})
    return {"num_crops": len(results), "results": results}


@router.get("/logs")
def recent_prediction_logs(limit: int = 25, db: Session = Depends(get_db)) -> list[dict]:
    rows = (
        db.query(PredictionLog)
        .order_by(PredictionLog.id.desc())
        .limit(max(1, min(limit, 100)))
        .all()
    )
    return [
        {
            "id": r.id,
            "checkpoint_id": r.checkpoint_id,
            "image_name": r.image_name,
            "top1_sku": r.top1_sku,
            "confidence": r.confidence,
            "entropy": r.entropy,
            "is_ood_rejected": r.is_ood_rejected,
            "inference_ms": r.inference_ms,
            "created_at": r.created_at.isoformat(),
        }
        for r in rows
    ]
