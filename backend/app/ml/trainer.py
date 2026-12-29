"""Module 4: Continual learning training controller and stage orchestrator."""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import random
import time
from typing import Callable, Literal

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from app.ml.backbone import (
    BiasCorrectionLayer,
    IncrementalProductNet,
    NetworkConfig,
    apply_weight_alignment,
)
from app.ml.baselines import ExemplarBuffer, knowledge_distillation_loss
from app.ml.data_pipeline import (
    CachedTensorDataset,
    GroceryImageDataset,
    IncrementalDatasetManifest,
    SampleRecord,
    build_gpu_train_augment,
    build_transforms,
)
from app.ml.ewc import EwcConfig, EwcConsolidator
from app.ml.metrics import (
    RunMetricsSummary,
    StageEvaluationResult,
    evaluate_stage_model,
    summarize_run,
)


MethodName = Literal[
    "seq_ft",
    "ewc_separate",
    "ewc_online",
    "lwf",
    "icarl",
    "ewc_cosine",
    "ewc_wa",
    "ewc_bic",
    "joint",
]


@dataclass
class TrainRunConfig:
    """Complete Table VI reproducible run configuration."""

    run_name: str
    method: MethodName = "ewc_separate"
    network: NetworkConfig = field(default_factory=NetworkConfig)
    ewc: EwcConfig = field(default_factory=EwcConfig)
    optimizer_name: str = "adamw"     # "adamw" or "sgd"
    learning_rate: float = 3e-4
    weight_decay: float = 1e-4
    batch_size: int = 32
    epochs_per_stage: int = 5
    scheduler_name: str = "cosine"    # "cosine" or "none"
    seed: int = 42
    use_amp: bool = True
    num_workers: int = 0
    lwf_alpha: float = 1.0
    lwf_temperature: float = 2.0
    replay_budget: int = 200
    bic_epochs: int = 5


def set_reproducible_seed(seed: int) -> None:
    """Pin Python, NumPy, and PyTorch random number generators."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _build_optimizer(
    params,
    config: TrainRunConfig,
) -> torch.optim.Optimizer:
    if config.optimizer_name == "adamw":
        return torch.optim.AdamW(params, lr=config.learning_rate, weight_decay=config.weight_decay)
    if config.optimizer_name == "sgd":
        return torch.optim.SGD(
            params, lr=config.learning_rate, momentum=0.9, weight_decay=config.weight_decay
        )
    raise ValueError(f"Unsupported optimizer: {config.optimizer_name}")


def _build_scheduler(
    optimizer: torch.optim.Optimizer,
    config: TrainRunConfig,
    epochs: int,
):
    if config.scheduler_name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    if config.scheduler_name == "none":
        return None
    raise ValueError(f"Unsupported scheduler: {config.scheduler_name}")


class _BiCWrappedModel(nn.Module):
    """Temporary wrapper applying BiasCorrectionLayer during evaluation/inference."""

    def __init__(self, base: IncrementalProductNet, bic: BiasCorrectionLayer, old_classes: int) -> None:
        super().__init__()
        self.base = base
        self.bic = bic
        self.old_classes = old_classes

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.bic(self.base(x), self.old_classes)


def run_incremental_experiment(
    manifest: IncrementalDatasetManifest,
    config: TrainRunConfig,
    output_dir: Path,
    progress_callback: Callable[[dict], None] | None = None,
) -> tuple[RunMetricsSummary, dict]:
    """Execute full T-stage CIL experiment (or joint non-incremental reference) and save artifacts."""
    set_reproducible_seed(config.seed)
    device = resolve_device()
    amp_enabled = bool(config.use_amp and device.type == "cuda")

    output_dir.mkdir(parents=True, exist_ok=True)
    train_tf, eval_tf = build_transforms(manifest.image_size)
    gpu_train_aug = build_gpu_train_augment(manifest.image_size).to(device)
    train_cache_side = max(manifest.image_size, int(round(manifest.image_size * 1.15)))
    use_tensor_cache = manifest.total_images <= 12000

    # Align network/ewc flags consistently with chosen method
    net_cfg = copy.deepcopy(config.network)
    ewc_cfg = copy.deepcopy(config.ewc)
    if config.method == "seq_ft":
        ewc_cfg.variant = "none"
        ewc_cfg.lambda_ewc = 0.0
    elif config.method == "ewc_separate":
        ewc_cfg.variant = "separate"
    elif config.method == "ewc_online":
        ewc_cfg.variant = "online"
    elif config.method == "ewc_cosine":
        ewc_cfg.variant = "separate"
        net_cfg.head_type = "cosine"
    elif config.method in ("ewc_wa", "ewc_bic"):
        ewc_cfg.variant = "separate"
    elif config.method in ("lwf", "icarl", "joint"):
        ewc_cfg.variant = "none"
        ewc_cfg.lambda_ewc = 0.0

    consolidator = EwcConsolidator(ewc_cfg)
    replay_buffer = ExemplarBuffer(max_total_exemplars=config.replay_budget) if config.method == "icarl" else None

    model: IncrementalProductNet | None = None
    teacher_model: IncrementalProductNet | None = None
    bic_layer: BiasCorrectionLayer | None = None

    cumulative_classes: list[str] = []
    cumulative_train_records: list[SampleRecord] = []
    cumulative_val_records: list[SampleRecord] = []
    stage_test_loaders: dict[int, DataLoader] = {}
    acc_history: dict[int, dict[int, float]] = {}
    stage_results: list[StageEvaluationResult] = []
    checkpoints_meta: list[dict] = []

    def emit(payload: dict) -> None:
        if progress_callback is not None:
            progress_callback(payload)

    emit(
        {
            "event": "run_started",
            "run_name": config.run_name,
            "method": config.method,
            "device": str(device),
            "num_stages": len(manifest.stages),
        }
    )

    for stage in manifest.stages:
        t_stage = stage.stage_idx
        old_num_classes = len(cumulative_classes)
        cumulative_classes.extend(stage.class_names)
        cumulative_train_records.extend(stage.train_records)
        cumulative_val_records.extend(stage.val_records)

        stage_test_ds = (
            CachedTensorDataset(stage.test_records, side_px=manifest.image_size, normalize_output=True)
            if use_tensor_cache
            else GroceryImageDataset(stage.test_records, transform=eval_tf)
        )
        stage_test_loaders[t_stage] = DataLoader(
            stage_test_ds,
            batch_size=config.batch_size,
            shuffle=False,
            num_workers=config.num_workers,
            pin_memory=(device.type == "cuda"),
        )

        # Build or expand model
        if config.method == "joint":
            # Non-incremental upper bound: fresh model on all D_{1:t} seen so far
            model = IncrementalProductNet(net_cfg, num_initial_classes=len(cumulative_classes)).to(device)
            train_records_for_stage = list(cumulative_train_records)
        else:
            if model is None:
                model = IncrementalProductNet(net_cfg, num_initial_classes=len(stage.class_names)).to(device)
            else:
                if config.method in ("lwf", "icarl"):
                    teacher_model = copy.deepcopy(model).to(device)
                    teacher_model.eval()
                    for p in teacher_model.parameters():
                        p.requires_grad = False
                model.expand_classes(len(stage.class_names))
                model.to(device)

            if config.method == "icarl" and replay_buffer is not None and t_stage > 1:
                train_records_for_stage = list(stage.train_records) + replay_buffer.all_records()
            else:
                train_records_for_stage = list(stage.train_records)

        train_ds = (
            CachedTensorDataset(train_records_for_stage, side_px=train_cache_side, normalize_output=False)
            if use_tensor_cache
            else GroceryImageDataset(train_records_for_stage, transform=train_tf)
        )
        train_loader = DataLoader(
            train_ds,
            batch_size=config.batch_size,
            shuffle=True,
            num_workers=config.num_workers,
            pin_memory=(device.type == "cuda"),
        )

        val_recs = cumulative_val_records if config.method == "joint" else stage.val_records
        stage_val_ds = (
            CachedTensorDataset(val_recs, side_px=manifest.image_size, normalize_output=True)
            if use_tensor_cache
            else GroceryImageDataset(val_recs, transform=eval_tf)
        )
        stage_val_loader = DataLoader(
            stage_val_ds,
            batch_size=config.batch_size,
            shuffle=False,
            num_workers=config.num_workers,
        )

        trainable_params = [p for p in model.parameters() if p.requires_grad]
        optimizer = _build_optimizer(trainable_params, config)
        scheduler = _build_scheduler(optimizer, config, config.epochs_per_stage)
        scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

        t0_stage = time.perf_counter()
        model.train()
        best_val_loss = float("inf")
        best_state = None

        for epoch in range(1, config.epochs_per_stage + 1):
            epoch_ce = 0.0
            epoch_reg = 0.0
            epoch_steps = 0

            for x, y in train_loader:
                x = x.to(device, non_blocking=True)
                if use_tensor_cache:
                    x = gpu_train_aug(x)
                y = y.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)

                with torch.amp.autocast("cuda", enabled=amp_enabled):
                    logits = model(x)
                    ce_loss = F.cross_entropy(logits, y)
                    reg_loss = torch.zeros((), device=device, dtype=torch.float32)

                    if t_stage > 1 and ewc_cfg.variant != "none" and ewc_cfg.lambda_ewc > 0.0:
                        reg_loss = consolidator.penalty(model, device=device)

                    if t_stage > 1 and config.method in ("lwf", "icarl") and teacher_model is not None:
                        with torch.no_grad():
                            t_logits = teacher_model(x)
                        reg_loss = reg_loss + config.lwf_alpha * knowledge_distillation_loss(
                            logits,
                            t_logits,
                            old_num_classes=old_num_classes,
                            temperature=config.lwf_temperature,
                        )

                    total_loss = ce_loss + reg_loss

                scaler.scale(total_loss).backward()
                scaler.step(optimizer)
                scaler.update()

                epoch_ce += float(ce_loss.item())
                epoch_reg += float(reg_loss.item())
                epoch_steps += 1

            if scheduler is not None:
                scheduler.step()

            # Stage-only validation tracking (Section VII-B: no prior stage val leakage!)
            model.eval()
            val_loss = 0.0
            val_correct = 0
            val_total = 0
            with torch.no_grad():
                for vx, vy in stage_val_loader:
                    vx = vx.to(device, non_blocking=True)
                    vy = vy.to(device, non_blocking=True)
                    vlogits = model(vx)
                    val_loss += float(F.cross_entropy(vlogits, vy, reduction="sum").item())
                    val_correct += int((vlogits.argmax(dim=1) == vy).sum().item())
                    val_total += int(vy.size(0))
            model.train()

            mean_val_loss = val_loss / max(1, val_total)
            val_acc = val_correct / max(1, val_total)
            if mean_val_loss <= best_val_loss:
                best_val_loss = mean_val_loss
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

            emit(
                {
                    "event": "epoch_end",
                    "stage": t_stage,
                    "epoch": epoch,
                    "epochs_total": config.epochs_per_stage,
                    "ce_loss": epoch_ce / max(1, epoch_steps),
                    "reg_loss": epoch_reg / max(1, epoch_steps),
                    "stage_val_acc": val_acc,
                    "stage_val_loss": mean_val_loss,
                }
            )

        if best_state is not None:
            model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

        # Optional replay-free Weight Alignment (Zhao et al.) or balanced BiC calibration
        eval_model: nn.Module = model
        if config.method == "ewc_wa" and t_stage > 1:
            apply_weight_alignment(model.head, old_num_classes)
        elif config.method == "ewc_bic" and t_stage > 1 and len(cumulative_val_records) > 0:
            # Balanced validation subset across seen classes (for bias-diagnosis ablation only)
            by_cls: dict[int, list[SampleRecord]] = {}
            for r in cumulative_val_records:
                by_cls.setdefault(r.class_idx, []).append(r)
            min_count = max(1, min(len(v) for v in by_cls.values()))
            balanced_val: list[SampleRecord] = []
            for cidx in sorted(by_cls.keys()):
                balanced_val.extend(by_cls[cidx][:min_count])

            bic_layer = BiasCorrectionLayer().to(device)
            bic_opt = torch.optim.Adam(bic_layer.parameters(), lr=0.05)
            bic_ds = GroceryImageDataset(balanced_val, transform=eval_tf)
            bic_loader = DataLoader(bic_ds, batch_size=config.batch_size, shuffle=True, num_workers=0)
            model.eval()
            for _ in range(config.bic_epochs):
                for bx, by in bic_loader:
                    bx, by = bx.to(device), by.to(device)
                    bic_opt.zero_grad()
                    with torch.no_grad():
                        raw_logits = model(bx)
                    corr_logits = bic_layer(raw_logits, old_num_classes)
                    loss = F.cross_entropy(corr_logits, by)
                    loss.backward()
                    bic_opt.step()
            eval_model = _BiCWrappedModel(model, bic_layer, old_num_classes).to(device)

        # Fisher estimation / exemplar update
        t0_fisher = time.perf_counter()
        if ewc_cfg.variant != "none":
            fisher_ds = (
                CachedTensorDataset(stage.train_records, side_px=manifest.image_size, normalize_output=True)
                if use_tensor_cache
                else GroceryImageDataset(stage.train_records, transform=eval_tf)
            )
            consolidator.consolidate(
                model=model,
                dataset=fisher_ds,
                stage_idx=t_stage,
                num_classes_at_stage=len(cumulative_classes),
                device=device,
                seed=config.seed + t_stage,
            )
        elif config.method == "icarl" and replay_buffer is not None:
            replay_buffer.update_with_stage(
                model=model,
                stage_train_records=stage.train_records,
                eval_transform=eval_tf,
                total_seen_classes=len(cumulative_classes),
                device=device,
            )
        fisher_sec = time.perf_counter() - t0_fisher
        stage_train_sec = time.perf_counter() - t0_stage

        s_theta_star, s_fisher = consolidator.state_byte_sizes()
        s_mem = replay_buffer.memory_bytes() if replay_buffer is not None else 0

        stage_eval = evaluate_stage_model(
            model=eval_model,
            stage_test_loaders=stage_test_loaders,
            cumulative_class_names=cumulative_classes,
            stage_idx=t_stage,
            acc_history=acc_history,
            device=device,
            stage_train_time_sec=stage_train_sec,
            fisher_time_sec=fisher_sec,
            size_fisher_bytes=s_fisher,
            size_anchor_bytes=s_theta_star,
            size_replay_bytes=s_mem,
            inference_batch_size=config.batch_size,
        )
        stage_results.append(stage_eval)

        # Save stage checkpoint + EWC state + class index mapping
        stage_dir = output_dir / f"stage_{t_stage}"
        stage_dir.mkdir(parents=True, exist_ok=True)
        weights_path = stage_dir / "model.pt"
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "network_config": asdict(net_cfg),
                "class_names": list(cumulative_classes),
                "stage_idx": t_stage,
                "method": config.method,
            },
            weights_path,
        )
        ewc_path = None
        if consolidator.snapshots:
            ewc_path = stage_dir / "ewc_state.pt"
            consolidator.save_state(ewc_path)

        checkpoints_meta.append(
            {
                "stage_idx": t_stage,
                "weights_path": str(weights_path),
                "ewc_path": str(ewc_path) if ewc_path else None,
                "class_names": list(cumulative_classes),
            }
        )

        emit(
            {
                "event": "stage_end",
                "stage": t_stage,
                "overall_acc": stage_eval.overall_acc,
                "old_class_acc": stage_eval.old_class_acc,
                "new_class_acc": stage_eval.new_class_acc,
                "forgetting_phi": stage_eval.forgetting_phi,
                "stage_train_time_sec": stage_eval.stage_train_time_sec,
                "total_storage_bytes": stage_eval.total_storage_bytes,
            }
        )

    summary = summarize_run(stage_results)
    report_payload = {
        "config": asdict(config),
        "dataset": {
            "name": manifest.dataset_name,
            "version": manifest.version,
            "license": manifest.license_name,
            "num_classes": manifest.num_classes,
            "total_images": manifest.total_images,
            "image_size": manifest.image_size,
            "num_stages": len(manifest.stages),
            "class_order": manifest.class_order,
        },
        "environment": {
            "device": str(device),
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
            "torch_version": torch.__version__,
            "non_incremental": (config.method == "joint"),
        },
        "summary": {
            "avg_incremental_acc": summary.avg_incremental_acc,
            "final_overall_acc": summary.final_overall_acc,
            "final_old_class_acc": summary.final_old_class_acc,
            "final_new_class_acc": summary.final_new_class_acc,
            "final_forgetting_phi": summary.final_forgetting_phi,
            "total_train_time_sec": summary.total_train_time_sec,
            "peak_storage_bytes": summary.peak_storage_bytes,
            "mean_inference_ms_per_image": summary.mean_inference_ms_per_image,
        },
        "stages": [asdict(r) for r in summary.stages],
        "checkpoints": checkpoints_meta,
    }
    (output_dir / "metrics.json").write_text(json.dumps(report_payload, indent=2), encoding="utf-8")

    emit({"event": "run_finished", "run_name": config.run_name, "summary": report_payload["summary"]})
    return summary, report_payload
