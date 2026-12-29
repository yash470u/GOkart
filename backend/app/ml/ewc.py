"""Module 3: Elastic Weight Consolidation (EWC) Fisher estimation and penalty engine."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset


FisherMode = Literal["sampled", "empirical"]
EwcVariant = Literal["none", "separate", "online"]
FisherNorm = Literal["none", "max", "mean"]


@dataclass
class EwcStateSnapshot:
    """Reference parameters theta* and diagonal Fisher importance F for one stage or running buffer."""

    stage_idx: int
    num_classes_at_stage: int
    theta_star: dict[str, torch.Tensor]
    fisher: dict[str, torch.Tensor]

    def byte_sizes(self) -> tuple[int, int]:
        """Return (S_theta_star_bytes, S_fisher_bytes) using exact tensor element byte counts."""
        s_theta = sum(t.numel() * t.element_size() for t in self.theta_star.values())
        s_fisher = sum(t.numel() * t.element_size() for t in self.fisher.values())
        return s_theta, s_fisher


@dataclass
class EwcConfig:
    """Configuration for EWC regularization (Table VI parameters)."""

    variant: EwcVariant = "separate"
    lambda_ewc: float = 50.0
    fisher_mode: FisherMode = "sampled"
    fisher_samples: int = 512
    fisher_norm: FisherNorm = "none"
    online_gamma: float = 0.9


class EwcConsolidator:
    """Manages diagonal Fisher estimation and quadratic EWC penalty across incremental stages."""

    def __init__(self, config: EwcConfig) -> None:
        self.config = config
        self.snapshots: list[EwcStateSnapshot] = []

    def estimate_diagonal_fisher(
        self,
        model: nn.Module,
        dataset,
        device: torch.device,
        seed: int = 42,
    ) -> dict[str, torch.Tensor]:
        """Estimate diagonal Fisher F_i = E[(d log p(y_hat|x; theta) / d theta_i)^2] (Eq. 2).

        Uses batch_size=1 so each sample's log-likelihood gradient is squared individually
        before averaging, avoiding cross-sample gradient cancellation inside minibatches.
        """
        was_training = model.training
        model.eval()

        n_total = len(dataset)
        if n_total == 0:
            raise ValueError("Cannot estimate Fisher on an empty dataset.")

        sample_count = min(n_total, self.config.fisher_samples) if self.config.fisher_samples > 0 else n_total
        gen = torch.Generator().manual_seed(seed)
        indices = torch.randperm(n_total, generator=gen)[:sample_count].tolist()
        subset = Subset(dataset, indices)
        loader = DataLoader(subset, batch_size=1, shuffle=False, num_workers=0)

        fisher_accum: dict[str, torch.Tensor] = {
            name: torch.zeros_like(param, device="cpu", dtype=torch.float32)
            for name, param in model.named_parameters()
            if param.requires_grad
        }

        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            model.zero_grad(set_to_none=True)

            logits = model(x)
            log_probs = F.log_softmax(logits, dim=1)
            if self.config.fisher_mode == "sampled":
                with torch.no_grad():
                    probs = torch.exp(log_probs)
                    target = torch.multinomial(probs, num_samples=1).squeeze(1)
            elif self.config.fisher_mode == "empirical":
                target = y
            else:
                raise ValueError(f"Unsupported fisher_mode: {self.config.fisher_mode}")

            loss = -log_probs.gather(1, target.unsqueeze(1)).sum()
            loss.backward()

            for name, param in model.named_parameters():
                if param.requires_grad and param.grad is not None:
                    fisher_accum[name] += (param.grad.detach().float().cpu() ** 2)

        for name in fisher_accum:
            fisher_accum[name] /= float(sample_count)

        if self.config.fisher_norm != "none":
            all_vals = torch.cat([t.flatten() for t in fisher_accum.values()])
            if self.config.fisher_norm == "max":
                denom = float(all_vals.max().item())
            elif self.config.fisher_norm == "mean":
                denom = float(all_vals.mean().item())
            else:
                raise ValueError(f"Unsupported fisher_norm: {self.config.fisher_norm}")
            if denom > 0.0:
                for name in fisher_accum:
                    fisher_accum[name] /= denom

        model.zero_grad(set_to_none=True)
        model.train(was_training)
        return fisher_accum

    def consolidate(
        self,
        model: nn.Module,
        dataset,
        stage_idx: int,
        num_classes_at_stage: int,
        device: torch.device,
        seed: int = 42,
    ) -> EwcStateSnapshot | None:
        """Capture theta*_t and diagonal Fisher F_t after stage t finishes."""
        if self.config.variant == "none":
            return None

        fisher_t = self.estimate_diagonal_fisher(model, dataset, device=device, seed=seed)
        theta_t = {
            name: param.detach().float().cpu().clone()
            for name, param in model.named_parameters()
            if param.requires_grad
        }

        if self.config.variant == "separate":
            snap = EwcStateSnapshot(
                stage_idx=stage_idx,
                num_classes_at_stage=num_classes_at_stage,
                theta_star=theta_t,
                fisher=fisher_t,
            )
            self.snapshots.append(snap)
            return snap

        if self.config.variant == "online":
            if not self.snapshots:
                snap = EwcStateSnapshot(
                    stage_idx=stage_idx,
                    num_classes_at_stage=num_classes_at_stage,
                    theta_star=theta_t,
                    fisher=fisher_t,
                )
                self.snapshots = [snap]
                return snap

            prev = self.snapshots[0]
            gamma = self.config.online_gamma
            merged_fisher: dict[str, torch.Tensor] = {}
            for name, f_new in fisher_t.items():
                if name in prev.fisher:
                    f_old = prev.fisher[name]
                    if f_old.shape == f_new.shape:
                        merged_fisher[name] = gamma * f_old + f_new
                    else:
                        # Classifier head grew along dim 0: pad old Fisher with zeros for new rows
                        padded_old = torch.zeros_like(f_new)
                        slices = tuple(slice(0, s) for s in f_old.shape)
                        padded_old[slices] = f_old
                        merged_fisher[name] = gamma * padded_old + f_new
                else:
                    merged_fisher[name] = f_new

            snap = EwcStateSnapshot(
                stage_idx=stage_idx,
                num_classes_at_stage=num_classes_at_stage,
                theta_star=theta_t,
                fisher=merged_fisher,
            )
            self.snapshots = [snap]
            return snap

        raise ValueError(f"Unsupported EWC variant: {self.config.variant}")

    def penalty(self, model: nn.Module, device: torch.device) -> torch.Tensor:
        """Compute quadratic EWC penalty (Eq. 3) across stored snapshots, leaving new rows unpenalized."""
        if (
            self.config.variant == "none"
            or self.config.lambda_ewc <= 0.0
            or not self.snapshots
        ):
            return torch.zeros((), device=device, dtype=torch.float32)

        total_penalty = torch.zeros((), device=device, dtype=torch.float32)
        param_map = {name: param for name, param in model.named_parameters() if param.requires_grad}

        for snap in self.snapshots:
            for name, param in param_map.items():
                if name not in snap.fisher:
                    continue
                f_tensor = snap.fisher[name].to(device=device, dtype=param.dtype)
                theta_ref = snap.theta_star[name].to(device=device, dtype=param.dtype)

                if param.shape == theta_ref.shape:
                    diff = param - theta_ref
                else:
                    # Classifier head expanded at dim 0: penalize only rows existing at snap stage
                    slices = tuple(slice(0, s) for s in theta_ref.shape)
                    diff = param[slices] - theta_ref

                total_penalty = total_penalty + torch.sum(f_tensor * (diff ** 2))

        return 0.5 * float(self.config.lambda_ewc) * total_penalty

    def state_byte_sizes(self) -> tuple[int, int]:
        """Return cumulative (S_theta_star_bytes, S_fisher_bytes) currently held in memory/disk."""
        s_theta = 0
        s_fisher = 0
        for snap in self.snapshots:
            t_b, f_b = snap.byte_sizes()
            s_theta += t_b
            s_fisher += f_b
        return s_theta, s_fisher

    def save_state(self, path) -> None:
        """Serialize snapshots to disk for checkpointing & exact storage sizing."""
        payload = [
            {
                "stage_idx": s.stage_idx,
                "num_classes_at_stage": s.num_classes_at_stage,
                "theta_star": s.theta_star,
                "fisher": s.fisher,
            }
            for s in self.snapshots
        ]
        torch.save(payload, path)

    def load_state(self, path) -> None:
        payload = torch.load(path, map_location="cpu", weights_only=True)
        self.snapshots = [
            EwcStateSnapshot(
                stage_idx=item["stage_idx"],
                num_classes_at_stage=item["num_classes_at_stage"],
                theta_star=item["theta_star"],
                fisher=item["fisher"],
            )
            for item in payload
        ]
