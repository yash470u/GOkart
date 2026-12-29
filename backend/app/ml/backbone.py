"""Module 2: Feature extractor g_phi and incrementally expandable classifier h_psi."""

from __future__ import annotations

from dataclasses import dataclass
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F


SUPPORTED_BACKBONES = {
    "resnet18": "resnet18",
    "resnet34": "resnet34",
    "resnet50": "resnet50",
    "mobilenetv3_large_100": "mobilenetv3_large_100",
    "convnext_tiny": "convnext_tiny",
}


class ExpandableClassifierHead(nn.Module):
    """Linear or cosine-normalized classifier supporting incremental row expansion."""

    def __init__(self, in_features: int, num_classes: int = 0, head_type: str = "linear") -> None:
        super().__init__()
        if head_type not in ("linear", "cosine"):
            raise ValueError(f"Unsupported head_type: {head_type}")
        self.in_features = in_features
        self.head_type = head_type
        self.weight = nn.Parameter(torch.empty(0, in_features))
        self.bias = nn.Parameter(torch.empty(0))
        self.scale = nn.Parameter(torch.tensor(16.0)) if head_type == "cosine" else None
        if num_classes > 0:
            self.expand_classes(num_classes)

    @property
    def num_classes(self) -> int:
        return int(self.weight.shape[0])

    @torch.no_grad()
    def expand_classes(self, num_new_classes: int, init_std: float = 0.01) -> tuple[int, int]:
        """Append weight and bias rows for newly arrived classes, preserving earlier rows exactly."""
        if num_new_classes <= 0:
            raise ValueError("num_new_classes must be positive.")

        old_classes = self.num_classes
        device = self.weight.device
        dtype = self.weight.dtype

        new_w = torch.empty(num_new_classes, self.in_features, device=device, dtype=dtype)
        nn.init.normal_(new_w, mean=0.0, std=init_std)
        new_b = torch.zeros(num_new_classes, device=device, dtype=dtype)

        if old_classes > 0:
            merged_w = torch.cat([self.weight.data, new_w], dim=0)
            merged_b = torch.cat([self.bias.data, new_b], dim=0)
        else:
            merged_w = new_w
            merged_b = new_b

        self.weight = nn.Parameter(merged_w)
        self.bias = nn.Parameter(merged_b)
        return old_classes, self.num_classes

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if self.num_classes == 0:
            raise RuntimeError("Classifier head has zero classes. Call expand_classes first.")
        if self.head_type == "cosine":
            feat_norm = F.normalize(features, p=2, dim=1)
            weight_norm = F.normalize(self.weight, p=2, dim=1)
            logits = F.linear(feat_norm, weight_norm)
            return logits * self.scale
        return F.linear(features, self.weight, self.bias)


class BiasCorrectionLayer(nn.Module):
    """Optional BiC-style affine correction (alpha * logit + beta) on new-stage logits."""

    def __init__(self) -> None:
        super().__init__()
        self.alpha = nn.Parameter(torch.ones(1))
        self.beta = nn.Parameter(torch.zeros(1))

    def forward(self, logits: torch.Tensor, old_num_classes: int) -> torch.Tensor:
        if old_num_classes <= 0 or old_num_classes >= logits.shape[1]:
            return logits
        old_logits = logits[:, :old_num_classes]
        new_logits = logits[:, old_num_classes:] * self.alpha + self.beta
        return torch.cat([old_logits, new_logits], dim=1)


@torch.no_grad()
def apply_weight_alignment(head: ExpandableClassifierHead, old_num_classes: int) -> float:
    """Replay-free Weight Alignment (Zhao et al.): align new-class weight norms to old-class mean norm."""
    if old_num_classes <= 0 or old_num_classes >= head.num_classes:
        return 1.0
    w_old = head.weight.data[:old_num_classes]
    w_new = head.weight.data[old_num_classes:]
    norm_old = w_old.norm(p=2, dim=1).mean()
    norm_new = w_new.norm(p=2, dim=1).mean().clamp(min=1e-8)
    gamma = float((norm_old / norm_new).item())
    head.weight.data[old_num_classes:] = w_new * gamma
    return gamma


@dataclass
class NetworkConfig:
    """Reproducible architecture configuration (Table VI)."""

    backbone_name: str = "resnet18"
    pretrained: bool = True
    freeze_policy: str = "none"  # "none", "early", "backbone"
    head_type: str = "linear"    # "linear", "cosine"
    init_std: float = 0.01


class IncrementalProductNet(nn.Module):
    """Backbone feature extractor g_phi paired with incrementally expandable head h_psi."""

    def __init__(self, config: NetworkConfig, num_initial_classes: int = 0) -> None:
        super().__init__()
        if config.backbone_name not in SUPPORTED_BACKBONES:
            raise ValueError(
                f"Unsupported backbone '{config.backbone_name}'. Choose from {list(SUPPORTED_BACKBONES)}"
            )
        self.config = config
        self.backbone = timm.create_model(
            SUPPORTED_BACKBONES[config.backbone_name],
            pretrained=config.pretrained,
            num_classes=0,
        )
        in_features = int(self.backbone.num_features)
        self.head = ExpandableClassifierHead(
            in_features=in_features,
            num_classes=num_initial_classes,
            head_type=config.head_type,
        )
        self.apply_freeze_policy(config.freeze_policy)

    def apply_freeze_policy(self, policy: str) -> None:
        """Apply fixed layer-freezing policy across all compared methods."""
        for p in self.backbone.parameters():
            p.requires_grad = True
        if policy == "none":
            return
        if policy == "backbone":
            for p in self.backbone.parameters():
                p.requires_grad = False
            return
        if policy == "early":
            for name, p in self.backbone.named_parameters():
                if any(prefix in name for prefix in ("conv1", "bn1", "layer1", "stem", "stages.0")):
                    p.requires_grad = False
            return
        raise ValueError(f"Unknown freeze_policy: {policy}")

    @property
    def num_classes(self) -> int:
        return self.head.num_classes

    def expand_classes(self, num_new_classes: int) -> tuple[int, int]:
        return self.head.expand_classes(num_new_classes, init_std=self.config.init_std)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.extract_features(x)
        return self.head(feats)

    def forward_with_features(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feats = self.extract_features(x)
        return self.head(feats), feats
