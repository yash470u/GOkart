"""Analytics, comparative benchmark summaries, and report export endpoints."""

from __future__ import annotations

import csv
import io
import json
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import PlainTextResponse
from sqlalchemy.orm import Session

from app.db.database import get_db
from app.db.models import Checkpoint, DatasetRecord, ExperimentRun, SkuClass
from app.ml.trainer import resolve_device
import torch


router = APIRouter(prefix="/analytics", tags=["analytics"])


@router.get("/overview")
def system_overview(db: Session = Depends(get_db)) -> dict:
    """Dashboard overview for Welcome screen (Figure 3.7)."""
    device = resolve_device()
    active_ckpt = db.query(Checkpoint).filter(Checkpoint.is_active.is_(True)).first()
    active_info = None
    if active_ckpt is not None and active_ckpt.stage_run is not None:
        sr = active_ckpt.stage_run
        run = sr.run
        active_info = {
            "checkpoint_id": active_ckpt.id,
            "run_name": run.run_name if run else "unknown",
            "method": run.method if run else "unknown",
            "stage_idx": sr.stage_idx,
            "num_classes": sr.num_seen_classes,
            "acc_overall": sr.acc_overall,
            "acc_old": sr.acc_old,
            "acc_new": sr.acc_new,
            "forgetting_phi": sr.forgetting_phi,
            "total_storage_bytes": active_ckpt.total_storage_bytes,
        }

    return {
        "hardware": {
            "device": str(device),
            "cuda_available": torch.cuda.is_available(),
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
            "torch_version": torch.__version__,
        },
        "counts": {
            "datasets": db.query(DatasetRecord).count(),
            "skus": db.query(SkuClass).count(),
            "active_skus": db.query(SkuClass).filter(SkuClass.status == "active").count(),
            "completed_runs": db.query(ExperimentRun).filter(ExperimentRun.status == "completed").count(),
            "checkpoints": db.query(Checkpoint).count(),
        },
        "active_checkpoint": active_info,
    }


@router.get("/comparison")
def compare_runs(dataset_id: Optional[int] = None, db: Session = Depends(get_db)) -> dict:
    """Aggregate completed runs for comparative charts (A_t, A_old/A_new, Phi_t, lambda, storage)."""
    q = db.query(ExperimentRun).filter(ExperimentRun.status == "completed")
    if dataset_id is not None:
        q = q.filter(ExperimentRun.dataset_id == dataset_id)
    runs = q.order_by(ExperimentRun.id.asc()).all()

    series = []
    for r in runs:
        series.append(
            {
                "id": r.id,
                "run_name": r.run_name,
                "method": r.method,
                "backbone": r.backbone,
                "head_type": r.head_type,
                "lambda_val": r.lambda_val,
                "fisher_mode": r.fisher_mode,
                "fisher_samples": r.fisher_samples,
                "gamma_decay": r.gamma_decay,
                "seed": r.seed,
                "avg_incremental_acc": r.avg_incremental_acc,
                "final_overall_acc": r.final_overall_acc,
                "final_old_acc": r.final_old_acc,
                "final_new_acc": r.final_new_acc,
                "final_forgetting_phi": r.final_forgetting_phi,
                "total_train_sec": r.total_train_sec,
                "peak_storage_bytes": r.peak_storage_bytes,
                "mean_inference_ms": r.mean_inference_ms,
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
                        "size_model_bytes": s.checkpoint.size_model_bytes if s.checkpoint else 0,
                        "size_fisher_bytes": s.checkpoint.size_fisher_bytes if s.checkpoint else 0,
                        "size_anchor_bytes": s.checkpoint.size_anchor_bytes if s.checkpoint else 0,
                        "size_replay_bytes": s.checkpoint.size_replay_bytes if s.checkpoint else 0,
                        "total_storage_bytes": s.checkpoint.total_storage_bytes if s.checkpoint else 0,
                    }
                    for s in r.stages
                ],
            }
        )
    return {"runs": series}


@router.get("/confusion/{run_id}/{stage_idx}")
def get_confusion_matrix(run_id: int, stage_idx: int, db: Session = Depends(get_db)) -> dict:
    run = db.get(ExperimentRun, run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="Run not found")
    stage = next((s for s in run.stages if s.stage_idx == stage_idx), None)
    if stage is None:
        raise HTTPException(status_code=404, detail="Stage not found")
    classes = json.loads(stage.checkpoint.class_names_json) if stage.checkpoint else []
    return {
        "run_name": run.run_name,
        "stage_idx": stage_idx,
        "classes": classes,
        "matrix": json.loads(stage.confusion_matrix_json or "[]"),
        "per_class_acc": json.loads(stage.per_class_acc_json or "{}"),
    }


@router.get("/export/csv")
def export_benchmark_csv(dataset_id: Optional[int] = None, db: Session = Depends(get_db)) -> PlainTextResponse:
    """Export all completed runs as CSV matching Table V & Section VIII metrics."""
    data = compare_runs(dataset_id=dataset_id, db=db)["runs"]
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "run_name",
            "method",
            "backbone",
            "head_type",
            "lambda",
            "fisher_mode",
            "fisher_samples",
            "seed",
            "avg_incremental_acc",
            "final_overall_acc",
            "final_old_acc",
            "final_new_acc",
            "final_forgetting_phi",
            "total_train_sec",
            "peak_storage_mb",
            "mean_inference_ms",
        ]
    )
    for r in data:
        writer.writerow(
            [
                r["run_name"],
                r["method"],
                r["backbone"],
                r["head_type"],
                r["lambda_val"],
                r["fisher_mode"],
                r["fisher_samples"],
                r["seed"],
                round(r["avg_incremental_acc"] or 0.0, 4),
                round(r["final_overall_acc"] or 0.0, 4),
                "" if r["final_old_acc"] is None else round(r["final_old_acc"], 4),
                round(r["final_new_acc"] or 0.0, 4),
                "" if r["final_forgetting_phi"] is None else round(r["final_forgetting_phi"], 4),
                round(r["total_train_sec"] or 0.0, 2),
                round((r["peak_storage_bytes"] or 0) / (1024 * 1024), 2),
                round(r["mean_inference_ms"] or 0.0, 3),
            ]
        )
    return PlainTextResponse(
        content=buf.getvalue(),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=gokart_benchmarks.csv"},
    )
