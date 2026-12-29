"""Contextual continual learning baselines (LwF distillation & iCaRL herding replay)."""

from __future__ import annotations

from pathlib import Path
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from app.ml.data_pipeline import GroceryImageDataset, SampleRecord


def knowledge_distillation_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    old_num_classes: int,
    temperature: float = 2.0,
) -> torch.Tensor:
    """LwF / iCaRL cross-distillation loss over old classes C_{1:t-1}."""
    if old_num_classes <= 0:
        return torch.zeros((), device=student_logits.device, dtype=student_logits.dtype)
    s_log_probs = F.log_softmax(student_logits[:, :old_num_classes] / temperature, dim=1)
    t_probs = F.softmax(teacher_logits[:, :old_num_classes] / temperature, dim=1)
    return F.kl_div(s_log_probs, t_probs, reduction="batchmean") * (temperature ** 2)


class ExemplarBuffer:
    """Fixed-budget exemplar memory with iCaRL-style herding selection and byte tracking."""

    def __init__(self, max_total_exemplars: int = 200) -> None:
        self.max_total_exemplars = max_total_exemplars
        self.per_class_records: dict[int, list[SampleRecord]] = {}

    def _per_class_quota(self, total_seen_classes: int) -> int:
        if total_seen_classes <= 0:
            return 0
        return max(1, self.max_total_exemplars // total_seen_classes)

    def trim_old_classes(self, total_seen_classes: int) -> None:
        quota = self._per_class_quota(total_seen_classes)
        for cidx in list(self.per_class_records.keys()):
            self.per_class_records[cidx] = self.per_class_records[cidx][:quota]

    @torch.no_grad()
    def update_with_stage(
        self,
        model: nn.Module,
        stage_train_records: list[SampleRecord],
        eval_transform,
        total_seen_classes: int,
        device: torch.device,
    ) -> None:
        """Select representative exemplars per new class via nearest-mean herding."""
        was_training = model.training
        model.eval()

        self.trim_old_classes(total_seen_classes)
        quota = self._per_class_quota(total_seen_classes)

        by_class: dict[int, list[SampleRecord]] = {}
        for rec in stage_train_records:
            by_class.setdefault(rec.class_idx, []).append(rec)

        for cidx, recs in by_class.items():
            if len(recs) <= quota:
                self.per_class_records[cidx] = list(recs)
                continue

            ds = GroceryImageDataset(recs, transform=eval_transform)
            loader = DataLoader(ds, batch_size=32, shuffle=False, num_workers=0)
            feats_list = []
            for x, _ in loader:
                x = x.to(device)
                f = model.extract_features(x)
                f = F.normalize(f, p=2, dim=1)
                feats_list.append(f.cpu().numpy())
            feats = np.concatenate(feats_list, axis=0)  # [N, D]
            class_mean = feats.mean(axis=0)

            selected_indices: list[int] = []
            running_sum = np.zeros_like(class_mean)
            used = set()
            for k in range(1, quota + 1):
                target = class_mean * k - running_sum
                best_idx = -1
                best_dist = float("inf")
                for i in range(len(recs)):
                    if i in used:
                        continue
                    dist = float(np.linalg.norm(target - feats[i]))
                    if dist < best_dist:
                        best_dist = dist
                        best_idx = i
                used.add(best_idx)
                selected_indices.append(best_idx)
                running_sum += feats[best_idx]

            self.per_class_records[cidx] = [recs[i] for i in selected_indices]

        model.train(was_training)

    def all_records(self) -> list[SampleRecord]:
        out: list[SampleRecord] = []
        for cidx in sorted(self.per_class_records.keys()):
            out.extend(self.per_class_records[cidx])
        return out

    def memory_bytes(self) -> int:
        """Measure actual disk byte footprint S_mem of kept exemplar image files."""
        total = 0
        for rec in self.all_records():
            p = Path(rec.path)
            if p.exists():
                total += os.path.getsize(p)
        return int(total)
