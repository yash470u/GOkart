"""Background continual-learning experiment & live incremental onboarding service."""

from __future__ import annotations

import json
from pathlib import Path
import queue
import threading
import time

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from app.config import CHECKPOINTS_DIR, DATASETS_DIR
from app.db.database import SessionLocal
from app.db.models import Checkpoint, DatasetRecord, ExperimentRun, SkuClass, StageRun
from app.ml.backbone import IncrementalProductNet, NetworkConfig
from app.ml.data_pipeline import (
    GroceryImageDataset,
    IncrementalDatasetManifest,
    SampleRecord,
    StageSplit,
    build_transforms,
)
from app.ml.ewc import EwcConfig, EwcConsolidator
from app.ml.metrics import evaluate_stage_model
from app.ml.trainer import TrainRunConfig, resolve_device, run_incremental_experiment, set_reproducible_seed


_RUN_QUEUES: dict[int, queue.Queue[dict]] = {}
_QUEUE_LOCK = threading.Lock()


def get_run_queue(run_id: int) -> queue.Queue[dict]:
    with _QUEUE_LOCK:
        if run_id not in _RUN_QUEUES:
            _RUN_QUEUES[run_id] = queue.Queue()
        return _RUN_QUEUES[run_id]


def _publish_event(run_id: int, event: dict) -> None:
    q = get_run_queue(run_id)
    q.put(event)


def launch_experiment_async(run_id: int, manifest_path: Path, run_cfg: TrainRunConfig) -> None:
    """Spawn a daemon thread executing the full incremental experiment and persisting results."""
    get_run_queue(run_id)

    def _worker() -> None:
        db = SessionLocal()
        try:
            run_row = db.get(ExperimentRun, run_id)
            if run_row is None:
                return
            run_row.status = "running"
            db.commit()

            manifest = IncrementalDatasetManifest.load(manifest_path)
            output_dir = CHECKPOINTS_DIR / f"run_{run_id}_{run_cfg.method}"

            def _cb(ev: dict) -> None:
                _publish_event(run_id, ev)

            summary, payload = run_incremental_experiment(
                manifest=manifest,
                config=run_cfg,
                output_dir=output_dir,
                progress_callback=_cb,
            )

            # Persist stage runs and checkpoints
            # Deactivate existing checkpoints only if user chooses or keep previous active if none
            any_active = db.query(Checkpoint).filter(Checkpoint.is_active.is_(True)).first()
            last_ckpt_id: int | None = None

            for stage_res, ckpt_meta in zip(summary.stages, payload["checkpoints"]):
                sr = StageRun(
                    run_id=run_id,
                    stage_idx=stage_res.stage_idx,
                    num_seen_classes=stage_res.num_seen_classes,
                    acc_overall=stage_res.overall_acc,
                    acc_old=stage_res.old_class_acc,
                    acc_new=stage_res.new_class_acc,
                    forgetting_phi=stage_res.forgetting_phi,
                    stage_time_sec=stage_res.stage_train_time_sec,
                    fisher_time_sec=stage_res.fisher_time_sec,
                    inference_ms_per_image=stage_res.inference_ms_per_image,
                    per_stage_acc_json=json.dumps(stage_res.per_stage_acc),
                    per_class_acc_json=json.dumps(stage_res.per_class_acc),
                    confusion_matrix_json=json.dumps(stage_res.confusion_matrix),
                )
                db.add(sr)
                db.flush()

                ckpt = Checkpoint(
                    stage_run_id=sr.id,
                    weights_path=ckpt_meta["weights_path"],
                    ewc_state_path=ckpt_meta["ewc_path"] or "",
                    class_names_json=json.dumps(ckpt_meta["class_names"]),
                    size_model_bytes=stage_res.size_model_bytes,
                    size_fisher_bytes=stage_res.size_fisher_bytes,
                    size_anchor_bytes=stage_res.size_anchor_bytes,
                    size_replay_bytes=stage_res.size_replay_bytes,
                    total_storage_bytes=stage_res.total_storage_bytes,
                    is_active=False,
                )
                db.add(ckpt)
                db.flush()
                last_ckpt_id = ckpt.id

            if any_active is None and last_ckpt_id is not None:
                ckpt_to_activate = db.get(Checkpoint, last_ckpt_id)
                if ckpt_to_activate is not None:
                    ckpt_to_activate.is_active = True

            run_row.status = "completed"
            run_row.avg_incremental_acc = summary.avg_incremental_acc
            run_row.final_overall_acc = summary.final_overall_acc
            run_row.final_old_acc = summary.final_old_class_acc
            run_row.final_new_acc = summary.final_new_class_acc
            run_row.final_forgetting_phi = summary.final_forgetting_phi
            run_row.total_train_sec = summary.total_train_time_sec
            run_row.peak_storage_bytes = summary.peak_storage_bytes
            run_row.mean_inference_ms = summary.mean_inference_ms_per_image
            run_row.metrics_json_path = str(output_dir / "metrics.json")
            db.commit()
            _publish_event(run_id, {"event": "db_committed", "run_id": run_id})
        except Exception as exc:
            db.rollback()
            run_row = db.get(ExperimentRun, run_id)
            if run_row is not None:
                run_row.status = "failed"
                run_row.error_message = str(exc)
                db.commit()
            _publish_event(run_id, {"event": "run_failed", "error": str(exc)})
        finally:
            db.close()

    t = threading.Thread(target=_worker, daemon=True)
    t.start()


def onboard_new_sku_stage(
    db,
    checkpoint: Checkpoint,
    new_class_images: dict[str, list[Path]],
    lambda_ewc: float = 50.0,
    epochs: int = 6,
    learning_rate: float = 3e-4,
    fisher_samples: int = 256,
) -> dict:
    """Incrementally train a new SKU stage on top of an existing active checkpoint using EWC."""
    stage_run = db.get(StageRun, checkpoint.stage_run_id)
    if stage_run is None or stage_run.run is None:
        raise ValueError("Selected checkpoint is not linked to an ExperimentRun.")
    parent_run = stage_run.run
    dataset_row = db.get(DatasetRecord, parent_run.dataset_id)
    if dataset_row is None:
        raise ValueError("Dataset record missing for run.")

    manifest = IncrementalDatasetManifest.load(Path(dataset_row.manifest_path))
    device = resolve_device()
    set_reproducible_seed(parent_run.seed + len(manifest.stages) + 1)

    payload = torch.load(checkpoint.weights_path, map_location="cpu", weights_only=True)
    net_cfg = NetworkConfig(**payload["network_config"])
    existing_classes: list[str] = list(payload["class_names"])

    new_names = [c for c in new_class_images.keys() if c not in existing_classes]
    if not new_names:
        raise ValueError("All supplied SKU names already exist in the active checkpoint.")

    model = IncrementalProductNet(net_cfg, num_initial_classes=len(existing_classes))
    model.load_state_dict(payload["model_state_dict"])
    model.to(device)

    ewc_cfg = EwcConfig(
        variant="separate" if lambda_ewc > 0 else "none",
        lambda_ewc=lambda_ewc,
        fisher_mode="sampled",
        fisher_samples=fisher_samples,
    )
    consolidator = EwcConsolidator(ewc_cfg)
    if checkpoint.ewc_state_path and Path(checkpoint.ewc_state_path).exists():
        consolidator.load_state(checkpoint.ewc_state_path)

    # Expand head for newly onboarded SKUs
    model.expand_classes(len(new_names))
    model.to(device)

    new_stage_idx = len(manifest.stages) + 1
    train_recs: list[SampleRecord] = []
    val_recs: list[SampleRecord] = []
    test_recs: list[SampleRecord] = []

    for offset, cname in enumerate(new_names):
        cidx = len(existing_classes) + offset
        manifest.class_order.append(cname)
        manifest.class_to_idx[cname] = cidx
        files = sorted(new_class_images[cname])
        if len(files) < 3:
            raise ValueError(f"New SKU '{cname}' requires at least 3 images (got {len(files)}).")
        n_test = max(1, len(files) // 5)
        n_val = max(1, len(files) // 5)
        if n_test + n_val >= len(files):
            n_test, n_val = 1, 1
        te, va, tr = files[:n_test], files[n_test : n_test + n_val], files[n_test + n_val :]
        train_recs.extend(SampleRecord(str(p), cname, cidx) for p in tr)
        val_recs.extend(SampleRecord(str(p), cname, cidx) for p in va)
        test_recs.extend(SampleRecord(str(p), cname, cidx) for p in te)

        db.add(
            SkuClass(
                dataset_id=dataset_row.id,
                sku_code=f"SKU-{cidx:04d}",
                label=cname,
                class_idx=cidx,
                stage_introduced=new_stage_idx,
                sample_count=len(files),
                status="active",
            )
        )

    manifest.num_classes = len(manifest.class_order)
    manifest.total_images += sum(len(v) for v in new_class_images.values())
    manifest.stages.append(
        StageSplit(
            stage_idx=new_stage_idx,
            class_names=new_names,
            class_to_idx={c: manifest.class_to_idx[c] for c in new_names},
            train_records=train_recs,
            val_records=val_recs,
            test_records=test_recs,
        )
    )
    updated_manifest_path = DATASETS_DIR / f"{dataset_row.name}_manifest_stage_{new_stage_idx}.json"
    manifest.save(updated_manifest_path)
    dataset_row.manifest_path = str(updated_manifest_path)
    dataset_row.num_classes = manifest.num_classes
    dataset_row.total_images = manifest.total_images

    train_tf, eval_tf = build_transforms(manifest.image_size)
    train_loader = DataLoader(
        GroceryImageDataset(train_recs, transform=train_tf),
        batch_size=min(16, len(train_recs)),
        shuffle=True,
        num_workers=0,
    )

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=learning_rate, weight_decay=1e-4
    )
    t0 = time.perf_counter()
    model.train()
    for _ in range(epochs):
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = F.cross_entropy(logits, y) + consolidator.penalty(model, device=device)
            loss.backward()
            optimizer.step()

    t0_f = time.perf_counter()
    if lambda_ewc > 0:
        consolidator.consolidate(
            model=model,
            dataset=GroceryImageDataset(train_recs, transform=eval_tf),
            stage_idx=new_stage_idx,
            num_classes_at_stage=manifest.num_classes,
            device=device,
            seed=parent_run.seed + new_stage_idx,
        )
    fisher_sec = time.perf_counter() - t0_f
    total_sec = time.perf_counter() - t0

    stage_test_loaders = {
        s.stage_idx: DataLoader(
            GroceryImageDataset(s.test_records, transform=eval_tf),
            batch_size=32,
            shuffle=False,
            num_workers=0,
        )
        for s in manifest.stages
    }
    acc_history: dict[int, dict[int, float]] = {}
    for prev_sr in parent_run.stages:
        raw_map = json.loads(prev_sr.per_stage_acc_json or "{}")
        acc_history[prev_sr.stage_idx] = {int(k): float(v) for k, v in raw_map.items()}

    s_theta_star, s_fisher = consolidator.state_byte_sizes()
    stage_eval = evaluate_stage_model(
        model=model,
        stage_test_loaders=stage_test_loaders,
        cumulative_class_names=manifest.class_order,
        stage_idx=new_stage_idx,
        acc_history=acc_history,
        device=device,
        stage_train_time_sec=total_sec,
        fisher_time_sec=fisher_sec,
        size_fisher_bytes=s_fisher,
        size_anchor_bytes=s_theta_star,
        size_replay_bytes=0,
    )

    stage_dir = CHECKPOINTS_DIR / f"run_{parent_run.id}_{parent_run.method}" / f"stage_{new_stage_idx}"
    stage_dir.mkdir(parents=True, exist_ok=True)
    weights_path = stage_dir / "model.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "network_config": payload["network_config"],
            "class_names": list(manifest.class_order),
            "stage_idx": new_stage_idx,
            "method": parent_run.method,
        },
        weights_path,
    )
    ewc_path = stage_dir / "ewc_state.pt"
    if consolidator.snapshots:
        consolidator.save_state(ewc_path)

    sr = StageRun(
        run_id=parent_run.id,
        stage_idx=new_stage_idx,
        num_seen_classes=stage_eval.num_seen_classes,
        acc_overall=stage_eval.overall_acc,
        acc_old=stage_eval.old_class_acc,
        acc_new=stage_eval.new_class_acc,
        forgetting_phi=stage_eval.forgetting_phi,
        stage_time_sec=stage_eval.stage_train_time_sec,
        fisher_time_sec=stage_eval.fisher_time_sec,
        inference_ms_per_image=stage_eval.inference_ms_per_image,
        per_stage_acc_json=json.dumps(stage_eval.per_stage_acc),
        per_class_acc_json=json.dumps(stage_eval.per_class_acc),
        confusion_matrix_json=json.dumps(stage_eval.confusion_matrix),
    )
    db.add(sr)
    db.flush()

    db.query(Checkpoint).update({Checkpoint.is_active: False})
    new_ckpt = Checkpoint(
        stage_run_id=sr.id,
        weights_path=str(weights_path),
        ewc_state_path=str(ewc_path) if consolidator.snapshots else "",
        class_names_json=json.dumps(manifest.class_order),
        size_model_bytes=stage_eval.size_model_bytes,
        size_fisher_bytes=stage_eval.size_fisher_bytes,
        size_anchor_bytes=stage_eval.size_anchor_bytes,
        size_replay_bytes=0,
        total_storage_bytes=stage_eval.total_storage_bytes,
        is_active=True,
    )
    db.add(new_ckpt)
    db.commit()

    return {
        "new_stage_idx": new_stage_idx,
        "added_skus": new_names,
        "checkpoint_id": new_ckpt.id,
        "overall_acc": stage_eval.overall_acc,
        "old_class_acc": stage_eval.old_class_acc,
        "new_class_acc": stage_eval.new_class_acc,
        "forgetting_phi": stage_eval.forgetting_phi,
        "stage_time_sec": stage_eval.stage_train_time_sec,
    }
