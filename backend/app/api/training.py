"""Experiment execution, SSE streaming, and checkpoint rollback endpoints."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.db.database import get_db
from app.db.models import Checkpoint, DatasetRecord, ExperimentRun
from app.ml.backbone import NetworkConfig
from app.ml.ewc import EwcConfig
from app.ml.trainer import MethodName, TrainRunConfig
from app.services.trainer_service import get_run_queue, launch_experiment_async


router = APIRouter(prefix="/runs", tags=["training"])


class StartRunRequest(BaseModel):
    dataset_id: int
    run_name: str
    method: MethodName = "ewc_separate"
    backbone: str = "resnet18"
    head_type: str = "linear"
    freeze_policy: str = "none"
    lambda_ewc: float = 50.0
    fisher_mode: str = "sampled"
    fisher_samples: int = 512
    fisher_norm: str = "none"
    online_gamma: float = 0.9
    epochs_per_stage: int = 5
    batch_size: int = 32
    learning_rate: float = 3e-4
    seed: int = 42
    replay_budget: int = 200


@router.get("")
def list_runs(dataset_id: Optional[int] = None, db: Session = Depends(get_db)) -> list[dict]:
    q = db.query(ExperimentRun)
    if dataset_id is not None:
        q = q.filter(ExperimentRun.dataset_id == dataset_id)
    rows = q.order_by(ExperimentRun.id.desc()).all()
    return [
        {
            "id": r.id,
            "dataset_id": r.dataset_id,
            "run_name": r.run_name,
            "method": r.method,
            "backbone": r.backbone,
            "head_type": r.head_type,
            "lambda_val": r.lambda_val,
            "fisher_mode": r.fisher_mode,
            "fisher_samples": r.fisher_samples,
            "gamma_decay": r.gamma_decay,
            "epochs_per_stage": r.epochs_per_stage,
            "seed": r.seed,
            "status": r.status,
            "avg_incremental_acc": r.avg_incremental_acc,
            "final_overall_acc": r.final_overall_acc,
            "final_old_acc": r.final_old_acc,
            "final_new_acc": r.final_new_acc,
            "final_forgetting_phi": r.final_forgetting_phi,
            "total_train_sec": r.total_train_sec,
            "peak_storage_bytes": r.peak_storage_bytes,
            "mean_inference_ms": r.mean_inference_ms,
        }
        for r in rows
    ]


@router.post("")
def start_run(req: StartRunRequest, db: Session = Depends(get_db)) -> dict:
    ds = db.get(DatasetRecord, req.dataset_id)
    if ds is None:
        raise HTTPException(status_code=404, detail="Dataset not found")
    if not ds.manifest_path or not Path(ds.manifest_path).exists():
        raise HTTPException(status_code=400, detail="Dataset manifest file missing")

    existing = db.query(ExperimentRun).filter(ExperimentRun.run_name == req.run_name).first()
    if existing is not None:
        raise HTTPException(status_code=409, detail=f"Run '{req.run_name}' already exists.")

    run_row = ExperimentRun(
        dataset_id=ds.id,
        run_name=req.run_name,
        method=req.method,
        backbone=req.backbone,
        head_type="cosine" if req.method == "ewc_cosine" else req.head_type,
        lambda_val=0.0 if req.method == "seq_ft" else req.lambda_ewc,
        fisher_mode=req.fisher_mode,
        fisher_samples=req.fisher_samples,
        gamma_decay=req.online_gamma,
        epochs_per_stage=req.epochs_per_stage,
        batch_size=req.batch_size,
        learning_rate=req.learning_rate,
        seed=req.seed,
        status="pending",
    )
    db.add(run_row)
    db.commit()
    db.refresh(run_row)

    train_cfg = TrainRunConfig(
        run_name=req.run_name,
        method=req.method,
        network=NetworkConfig(
            backbone_name=req.backbone,
            pretrained=True,
            freeze_policy=req.freeze_policy,
            head_type="cosine" if req.method == "ewc_cosine" else req.head_type,
        ),
        ewc=EwcConfig(
            variant="online" if req.method == "ewc_online" else "separate",
            lambda_ewc=req.lambda_ewc,
            fisher_mode=req.fisher_mode,  # type: ignore[arg-type]
            fisher_samples=req.fisher_samples,
            fisher_norm=req.fisher_norm,  # type: ignore[arg-type]
            online_gamma=req.online_gamma,
        ),
        batch_size=req.batch_size,
        epochs_per_stage=req.epochs_per_stage,
        learning_rate=req.learning_rate,
        seed=req.seed,
        replay_budget=req.replay_budget,
    )
    launch_experiment_async(run_row.id, Path(ds.manifest_path), train_cfg)
    return {"run_id": run_row.id, "status": "pending"}


@router.get("/{run_id}")
def get_run_detail(run_id: int, db: Session = Depends(get_db)) -> dict:
    run_row = db.get(ExperimentRun, run_id)
    if run_row is None:
        raise HTTPException(status_code=404, detail="Experiment run not found")
    return {
        "id": run_row.id,
        "run_name": run_row.run_name,
        "method": run_row.method,
        "backbone": run_row.backbone,
        "lambda_val": run_row.lambda_val,
        "fisher_mode": run_row.fisher_mode,
        "status": run_row.status,
        "error_message": run_row.error_message,
        "summary": {
            "avg_incremental_acc": run_row.avg_incremental_acc,
            "final_overall_acc": run_row.final_overall_acc,
            "final_old_acc": run_row.final_old_acc,
            "final_new_acc": run_row.final_new_acc,
            "final_forgetting_phi": run_row.final_forgetting_phi,
            "total_train_sec": run_row.total_train_sec,
            "peak_storage_bytes": run_row.peak_storage_bytes,
            "mean_inference_ms": run_row.mean_inference_ms,
        },
        "stages": [
            {
                "stage_idx": s.stage_idx,
                "num_seen_classes": s.num_seen_classes,
                "acc_overall": s.acc_overall,
                "acc_old": s.acc_old,
                "acc_new": s.acc_new,
                "forgetting_phi": s.forgetting_phi,
                "stage_time_sec": s.stage_time_sec,
                "fisher_time_sec": s.fisher_time_sec,
                "inference_ms_per_image": s.inference_ms_per_image,
                "per_stage_acc": json.loads(s.per_stage_acc_json or "{}"),
                "checkpoint_id": s.checkpoint.id if s.checkpoint else None,
                "storage": {
                    "model_bytes": s.checkpoint.size_model_bytes if s.checkpoint else 0,
                    "fisher_bytes": s.checkpoint.size_fisher_bytes if s.checkpoint else 0,
                    "anchor_bytes": s.checkpoint.size_anchor_bytes if s.checkpoint else 0,
                    "replay_bytes": s.checkpoint.size_replay_bytes if s.checkpoint else 0,
                    "total_bytes": s.checkpoint.total_storage_bytes if s.checkpoint else 0,
                },
            }
            for s in run_row.stages
        ],
    }


@router.get("/{run_id}/stream")
async def stream_run_progress(run_id: int):
    """Server-Sent Events endpoint streaming live training epochs and stage metrics."""
    q = get_run_queue(run_id)

    async def _gen():
        while True:
            try:
                ev = q.get_nowait()
                yield f"data: {json.dumps(ev)}\n\n"
                if ev.get("event") in ("db_committed", "run_failed"):
                    break
            except Exception:
                await asyncio.sleep(0.35)
                yield ": keepalive\n\n"

    return StreamingResponse(_gen(), media_type="text/event-stream")


@router.get("/checkpoints/all")
def list_checkpoints(db: Session = Depends(get_db)) -> list[dict]:
    rows = db.query(Checkpoint).order_by(Checkpoint.id.desc()).all()
    out = []
    for ck in rows:
        sr = ck.stage_run
        run = sr.run if sr else None
        out.append(
            {
                "id": ck.id,
                "run_id": run.id if run else None,
                "run_name": run.run_name if run else "unknown",
                "method": run.method if run else "unknown",
                "lambda_val": run.lambda_val if run else 0.0,
                "stage_idx": sr.stage_idx if sr else 1,
                "num_classes": sr.num_seen_classes if sr else 0,
                "acc_overall": sr.acc_overall if sr else 0.0,
                "acc_old": sr.acc_old if sr else None,
                "acc_new": sr.acc_new if sr else 0.0,
                "total_storage_bytes": ck.total_storage_bytes,
                "is_active": ck.is_active,
            }
        )
    return out


@router.post("/checkpoints/{checkpoint_id}/activate")
def activate_checkpoint(checkpoint_id: int, db: Session = Depends(get_db)) -> dict:
    """Switch active inference checkpoint (supports rollback to an earlier safe stage)."""
    target = db.get(Checkpoint, checkpoint_id)
    if target is None:
        raise HTTPException(status_code=404, detail="Checkpoint not found")
    db.query(Checkpoint).update({Checkpoint.is_active: False})
    target.is_active = True
    db.commit()
    return {"active_checkpoint_id": target.id, "status": "activated"}
