"""Module 5: Continual learning metrics (accuracy, forgetting, storage S, and timing)."""

from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader


@dataclass
class StageEvaluationResult:
    """All metrics captured after finishing stage t on cumulative test set C_1:t."""

    stage_idx: int
    num_seen_classes: int
    overall_acc: float                  # A_t
    old_class_acc: float | None         # A_t^old (None at stage 1)
    new_class_acc: float                # A_t^new
    forgetting_phi: float | None        # Phi_t (Eq. 6, None at stage 1)
    per_stage_acc: dict[int, float]     # a_{t, j} for j <= t
    per_class_acc: dict[str, float]     # per SKU class accuracy
    confusion_matrix: list[list[int]]
    stage_train_time_sec: float         # tau_t (including Fisher pass)
    fisher_time_sec: float
    inference_ms_per_image: float
    inference_ms_per_batch: float
    inference_batch_size: int
    size_model_bytes: int               # S_theta
    size_fisher_bytes: int              # S_F
    size_anchor_bytes: int              # S_theta*
    size_replay_bytes: int              # S_mem
    total_storage_bytes: int            # S = S_theta + S_F + S_theta* + S_mem


@dataclass
class RunMetricsSummary:
    """Aggregate summary across stages 1..T for one experiment run."""

    avg_incremental_acc: float          # A_bar (Eq. 5)
    final_overall_acc: float            # A_T
    final_old_class_acc: float | None
    final_new_class_acc: float
    final_forgetting_phi: float | None
    total_train_time_sec: float         # T_train = sum tau_t
    peak_storage_bytes: int
    mean_inference_ms_per_image: float
    stages: list[StageEvaluationResult] = field(default_factory=list)


def compute_forgetting_phi(
    acc_history: dict[int, dict[int, float]],
    stage_idx: int,
) -> float | None:
    """Compute Eq. (6): Phi_t = (1/(t-1)) sum_{j=1}^{t-1} max_{l in j..t-1} (a_{l,j} - a_{t,j})."""
    if stage_idx <= 1:
        return None
    total = 0.0
    for j in range(1, stage_idx):
        best_prev = max(acc_history[l][j] for l in range(j, stage_idx))
        current = acc_history[stage_idx][j]
        total += best_prev - current
    return total / float(stage_idx - 1)


def compute_model_param_bytes(model: nn.Module) -> int:
    """Exact parameter + buffer byte size S_theta of the model."""
    total = sum(p.numel() * p.element_size() for p in model.parameters())
    total += sum(b.numel() * b.element_size() for b in model.buffers())
    return int(total)


@torch.no_grad()
def evaluate_stage_model(
    model: nn.Module,
    stage_test_loaders: dict[int, DataLoader],
    cumulative_class_names: Sequence[str],
    stage_idx: int,
    acc_history: dict[int, dict[int, float]],
    device: torch.device,
    stage_train_time_sec: float,
    fisher_time_sec: float,
    size_fisher_bytes: int,
    size_anchor_bytes: int,
    size_replay_bytes: int,
    inference_batch_size: int = 32,
) -> StageEvaluationResult:
    """Evaluate model over C_1:t without task IDs and compute all paper Section VIII metrics."""
    was_training = model.training
    model.eval()

    num_seen = len(cumulative_class_names)
    cm = np.zeros((num_seen, num_seen), dtype=np.int64)
    per_stage_acc: dict[int, float] = {}

    old_correct = 0
    old_total = 0
    new_correct = 0
    new_total = 0

    total_infer_sec = 0.0
    total_images = 0
    total_batches = 0

    for j in sorted(stage_test_loaders.keys()):
        loader = stage_test_loaders[j]
        stage_correct = 0
        stage_total = 0

        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y_np = y.numpy()

            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            logits = model(x)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            total_infer_sec += time.perf_counter() - t0

            preds = logits.argmax(dim=1).cpu().numpy()
            batch_n = int(len(y_np))
            total_images += batch_n
            total_batches += 1

            for yt, yp in zip(y_np, preds):
                cm[int(yt), int(yp)] += 1
                if int(yt) == int(yp):
                    stage_correct += 1
            stage_total += batch_n

        a_tj = float(stage_correct / stage_total) if stage_total > 0 else 0.0
        per_stage_acc[j] = a_tj

        if j < stage_idx:
            old_correct += stage_correct
            old_total += stage_total
        elif j == stage_idx:
            new_correct += stage_correct
            new_total += stage_total

    acc_history[stage_idx] = per_stage_acc
    total_correct = int(np.trace(cm))
    overall_acc = float(total_correct / total_images) if total_images > 0 else 0.0
    old_acc = float(old_correct / old_total) if old_total > 0 else None
    new_acc = float(new_correct / new_total) if new_total > 0 else 0.0
    phi_t = compute_forgetting_phi(acc_history, stage_idx)

    per_class_acc: dict[str, float] = {}
    for c_idx, cname in enumerate(cumulative_class_names):
        row_sum = int(cm[c_idx].sum())
        per_class_acc[cname] = float(cm[c_idx, c_idx] / row_sum) if row_sum > 0 else 0.0

    ms_per_image = (total_infer_sec * 1000.0 / total_images) if total_images > 0 else 0.0
    ms_per_batch = (total_infer_sec * 1000.0 / total_batches) if total_batches > 0 else 0.0

    s_model = compute_model_param_bytes(model)
    s_total = s_model + size_fisher_bytes + size_anchor_bytes + size_replay_bytes

    model.train(was_training)

    return StageEvaluationResult(
        stage_idx=stage_idx,
        num_seen_classes=num_seen,
        overall_acc=overall_acc,
        old_class_acc=old_acc,
        new_class_acc=new_acc,
        forgetting_phi=phi_t,
        per_stage_acc=per_stage_acc,
        per_class_acc=per_class_acc,
        confusion_matrix=cm.tolist(),
        stage_train_time_sec=stage_train_time_sec,
        fisher_time_sec=fisher_time_sec,
        inference_ms_per_image=ms_per_image,
        inference_ms_per_batch=ms_per_batch,
        inference_batch_size=inference_batch_size,
        size_model_bytes=s_model,
        size_fisher_bytes=size_fisher_bytes,
        size_anchor_bytes=size_anchor_bytes,
        size_replay_bytes=size_replay_bytes,
        total_storage_bytes=s_total,
    )


def summarize_run(stage_results: Sequence[StageEvaluationResult]) -> RunMetricsSummary:
    """Aggregate stage evaluations into run-level summary metrics (Eq. 5 & Section VIII)."""
    if not stage_results:
        raise ValueError("Cannot summarize an empty stage_results sequence.")
    avg_inc_acc = sum(r.overall_acc for r in stage_results) / float(len(stage_results))
    last = stage_results[-1]
    total_train_sec = sum(r.stage_train_time_sec for r in stage_results)
    peak_storage = max(r.total_storage_bytes for r in stage_results)
    mean_latency = sum(r.inference_ms_per_image for r in stage_results) / float(len(stage_results))
    return RunMetricsSummary(
        avg_incremental_acc=avg_inc_acc,
        final_overall_acc=last.overall_acc,
        final_old_class_acc=last.old_class_acc,
        final_new_class_acc=last.new_class_acc,
        final_forgetting_phi=last.forgetting_phi,
        total_train_time_sec=total_train_sec,
        peak_storage_bytes=peak_storage,
        mean_inference_ms_per_image=mean_latency,
        stages=list(stage_results),
    )
