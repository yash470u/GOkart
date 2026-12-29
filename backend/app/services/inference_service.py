"""Live inference, OOD rejection, and side-by-side checkpoint comparison service."""

from __future__ import annotations

from collections import OrderedDict
import gc
import io
import json
import math
from pathlib import Path
import threading
import time

from PIL import Image
import torch
import torch.nn.functional as F
from sqlalchemy.orm import Session

from app.config import settings
from app.db.models import Checkpoint, PredictionLog, SkuClass, StageRun
from app.ml.backbone import IncrementalProductNet, NetworkConfig
from app.ml.data_pipeline import build_transforms
from app.ml.trainer import resolve_device


_MODEL_CACHE: OrderedDict[tuple[str, int], tuple[IncrementalProductNet, list[str], dict]] = OrderedDict()
_CACHE_LOCK = threading.Lock()


def _load_model_cached(weights_path_str: str, mtime_ns: int) -> tuple[IncrementalProductNet, list[str], dict]:
    """Load checkpoint weights into memory with an LRU cache bounded by settings.model_cache_size."""
    key = (weights_path_str, mtime_ns)
    max_items = max(1, int(settings.model_cache_size))
    with _CACHE_LOCK:
        cached = _MODEL_CACHE.get(key)
        if cached is not None:
            _MODEL_CACHE.move_to_end(key)
            return cached

    payload = torch.load(weights_path_str, map_location="cpu", weights_only=True)
    net_cfg = NetworkConfig(**payload["network_config"])
    class_names: list[str] = list(payload["class_names"])
    model = IncrementalProductNet(net_cfg, num_initial_classes=len(class_names))
    model.load_state_dict(payload["model_state_dict"])
    device = resolve_device()
    model.to(device)
    model.eval()
    entry = (model, class_names, payload)

    evicted = False
    with _CACHE_LOCK:
        _MODEL_CACHE[key] = entry
        _MODEL_CACHE.move_to_end(key)
        while len(_MODEL_CACHE) > max_items:
            _MODEL_CACHE.popitem(last=False)
            evicted = True
    if evicted:
        gc.collect()
    return entry


def _get_model_for_checkpoint(checkpoint: Checkpoint) -> tuple[IncrementalProductNet, list[str], dict]:
    path = Path(checkpoint.weights_path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint weights missing at {path}")
    return _load_model_cached(str(path), path.stat().st_mtime_ns)


@torch.no_grad()
def predict_image_bytes(
    db: Session,
    checkpoint: Checkpoint,
    image_bytes: bytes,
    image_name: str,
    top_k: int = 5,
    ood_threshold: float | None = None,
    log_prediction: bool = True,
) -> dict:
    """Run top-k inference on uploaded image bytes with OOD rejection & stage provenance."""
    threshold = settings.ood_confidence_threshold if ood_threshold is None else float(ood_threshold)
    model, class_names, meta = _get_model_for_checkpoint(checkpoint)
    device = next(model.parameters()).device

    _, eval_tf = build_transforms(settings.default_image_size)
    with Image.open(io.BytesIO(image_bytes)) as raw_img:
        rgb_img = raw_img.convert("RGB")
    tensor = eval_tf(rgb_img).unsqueeze(0).to(device)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    logits = model(tensor)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    infer_ms = (time.perf_counter() - t0) * 1000.0

    probs = F.softmax(logits, dim=1).squeeze(0)
    entropy = float(-torch.sum(probs * torch.log(probs.clamp(min=1e-12))).item())
    max_entropy = math.log(max(2, len(class_names)))
    norm_entropy = entropy / max_entropy if max_entropy > 0 else 0.0

    # Resolve stage_introduced & retirement status from DB
    stage_run = db.get(StageRun, checkpoint.stage_run_id)
    dataset_id = stage_run.run.dataset_id if stage_run and stage_run.run else None
    sku_lookup: dict[str, SkuClass] = {}
    if dataset_id is not None:
        skus = db.query(SkuClass).filter(SkuClass.dataset_id == dataset_id).all()
        sku_lookup = {s.label: s for s in skus}

    k = min(top_k, len(class_names))
    top_vals, top_idxs = torch.topk(probs, k=k)
    predictions = []
    for prob_val, idx_val in zip(top_vals.tolist(), top_idxs.tolist()):
        label = class_names[idx_val]
        sku_row = sku_lookup.get(label)
        predictions.append(
            {
                "class_idx": idx_val,
                "label": label,
                "sku_code": sku_row.sku_code if sku_row else f"SKU-{idx_val:04d}",
                "stage_introduced": sku_row.stage_introduced if sku_row else 1,
                "status": sku_row.status if sku_row else "active",
                "confidence": float(prob_val),
            }
        )

    top1 = predictions[0] if predictions else {"label": "UNKNOWN", "confidence": 0.0, "status": "active"}
    is_ood = bool(top1["confidence"] < threshold)
    is_retired = bool(top1["status"] == "retired")

    if log_prediction:
        log_row = PredictionLog(
            checkpoint_id=checkpoint.id,
            image_name=image_name[:255],
            top1_sku=top1["label"],
            confidence=float(top1["confidence"]),
            entropy=float(norm_entropy),
            is_ood_rejected=is_ood,
            inference_ms=float(infer_ms),
        )
        db.add(log_row)
        db.commit()

    return {
        "checkpoint_id": checkpoint.id,
        "method": meta.get("method", "unknown"),
        "stage_idx": meta.get("stage_idx", 1),
        "num_classes": len(class_names),
        "top1_label": "OUT_OF_CATALOG" if is_ood else top1["label"],
        "raw_top1_label": top1["label"],
        "confidence": float(top1["confidence"]),
        "normalized_entropy": float(norm_entropy),
        "ood_threshold": threshold,
        "is_ood_rejected": is_ood,
        "is_retired_sku": is_retired,
        "inference_ms": float(infer_ms),
        "device": str(device),
        "predictions": predictions,
    }


def load_checkpoint_metadata(checkpoint: Checkpoint) -> dict:
    classes = json.loads(checkpoint.class_names_json or "[]")
    return {
        "id": checkpoint.id,
        "stage_run_id": checkpoint.stage_run_id,
        "is_active": checkpoint.is_active,
        "num_classes": len(classes),
        "size_model_bytes": checkpoint.size_model_bytes,
        "size_fisher_bytes": checkpoint.size_fisher_bytes,
        "size_anchor_bytes": checkpoint.size_anchor_bytes,
        "size_replay_bytes": checkpoint.size_replay_bytes,
        "total_storage_bytes": checkpoint.total_storage_bytes,
    }
