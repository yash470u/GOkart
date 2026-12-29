"""Unit tests verifying Modules 1-5 math, head expansion, Fisher estimation, and forgetting."""

from __future__ import annotations

from pathlib import Path
import sys

from PIL import Image
import pytest
import torch

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.ml.backbone import IncrementalProductNet, NetworkConfig, apply_weight_alignment
from app.ml.data_pipeline import (
    GroceryImageDataset,
    build_incremental_manifest,
    build_transforms,
)
from app.ml.ewc import EwcConfig, EwcConsolidator
from app.ml.metrics import compute_forgetting_phi
from app.ml.trainer import TrainRunConfig, run_incremental_experiment


def _create_synthetic_dataset(root: Path, num_classes: int = 6, imgs_per_class: int = 8) -> None:
    for c in range(num_classes):
        cdir = root / f"sku_{c:02d}"
        cdir.mkdir(parents=True, exist_ok=True)
        color = ((c * 43) % 255, (c * 87) % 255, (c * 131) % 255)
        for i in range(imgs_per_class):
            img = Image.new("RGB", (64, 64), color=color)
            img.save(cdir / f"img_{i:02d}.jpg")


def test_disjoint_stage_manifest(tmp_path: Path) -> None:
    ds_dir = tmp_path / "syn_groceries"
    _create_synthetic_dataset(ds_dir, num_classes=6, imgs_per_class=8)
    manifest = build_incremental_manifest(
        root_dir=ds_dir,
        dataset_name="syn",
        image_size=64,
        seed=123,
        initial_classes=2,
        classes_per_stage=2,
    )
    assert len(manifest.stages) == 3
    seen: set[str] = set()
    for st in manifest.stages:
        assert not (seen & set(st.class_names))
        seen.update(st.class_names)
        assert len(st.train_records) > 0
        assert len(st.val_records) > 0
        assert len(st.test_records) > 0


def test_expandable_head_preserves_old_weights() -> None:
    cfg = NetworkConfig(backbone_name="resnet18", pretrained=False, head_type="linear")
    net = IncrementalProductNet(cfg, num_initial_classes=3)
    old_w = net.head.weight.detach().clone()
    old_b = net.head.bias.detach().clone()

    prev_c, new_c = net.expand_classes(2)
    assert prev_c == 3
    assert new_c == 5
    assert torch.allclose(net.head.weight[:3], old_w)
    assert torch.allclose(net.head.bias[:3], old_b)


def test_ewc_penalty_zero_at_anchor_and_unpenalized_new_rows(tmp_path: Path) -> None:
    ds_dir = tmp_path / "syn"
    _create_synthetic_dataset(ds_dir, num_classes=4, imgs_per_class=6)
    manifest = build_incremental_manifest(
        root_dir=ds_dir,
        dataset_name="syn_ewc",
        image_size=64,
        seed=42,
        num_stages=2,
    )
    _, eval_tf = build_transforms(64)
    cfg = NetworkConfig(backbone_name="resnet18", pretrained=False)
    net = IncrementalProductNet(cfg, num_initial_classes=len(manifest.stages[0].class_names))

    ewc = EwcConsolidator(
        EwcConfig(variant="separate", lambda_ewc=100.0, fisher_mode="sampled", fisher_samples=8)
    )
    ds1 = GroceryImageDataset(manifest.stages[0].train_records, transform=eval_tf)
    ewc.consolidate(net, ds1, stage_idx=1, num_classes_at_stage=2, device=torch.device("cpu"))

    # Expand classifier for stage 2
    net.expand_classes(2)
    # At exact anchor (and arbitrary new rows), penalty must still be exactly zero!
    pen_at_anchor = ewc.penalty(net, device=torch.device("cpu"))
    assert pen_at_anchor.item() == pytest.approx(0.0, abs=1e-7)

    # Perturbing ONLY new rows must keep penalty zero; perturbing old rows increases penalty
    with torch.no_grad():
        net.head.weight[2:] += 5.0
    assert ewc.penalty(net, device=torch.device("cpu")).item() == pytest.approx(0.0, abs=1e-7)

    with torch.no_grad():
        net.head.weight[:2] += 1.0
    assert ewc.penalty(net, device=torch.device("cpu")).item() > 0.0


def test_forgetting_phi_formula() -> None:
    # Stage 1: a_{1,1}=0.9
    # Stage 2: a_{2,1}=0.7, a_{2,2}=0.8 -> Phi_2 = (0.9 - 0.7)/1 = 0.2
    # Stage 3: a_{3,1}=0.6, a_{3,2}=0.5, a_{3,3}=0.85 -> Phi_3 = ((0.9-0.6) + (0.8-0.5))/2 = 0.3
    hist = {
        1: {1: 0.9},
        2: {1: 0.7, 2: 0.8},
        3: {1: 0.6, 2: 0.5, 3: 0.85},
    }
    assert compute_forgetting_phi(hist, 1) is None
    assert compute_forgetting_phi(hist, 2) == pytest.approx(0.2, abs=1e-6)
    assert compute_forgetting_phi(hist, 3) == pytest.approx(0.3, abs=1e-6)


def test_weight_alignment_balances_norms() -> None:
    cfg = NetworkConfig(backbone_name="resnet18", pretrained=False)
    net = IncrementalProductNet(cfg, num_initial_classes=2)
    with torch.no_grad():
        net.head.weight.fill_(1.0)
    net.expand_classes(2)
    with torch.no_grad():
        net.head.weight[2:].fill_(4.0)
    gamma = apply_weight_alignment(net.head, old_num_classes=2)
    assert gamma == pytest.approx(0.25, abs=1e-5)
    old_norm = net.head.weight[:2].norm(p=2, dim=1).mean().item()
    new_norm = net.head.weight[2:].norm(p=2, dim=1).mean().item()
    assert old_norm == pytest.approx(new_norm, abs=1e-4)


def test_end_to_end_smoke_experiment(tmp_path: Path) -> None:
    ds_dir = tmp_path / "syn_smoke"
    _create_synthetic_dataset(ds_dir, num_classes=4, imgs_per_class=6)
    manifest = build_incremental_manifest(
        root_dir=ds_dir,
        dataset_name="syn_smoke",
        image_size=64,
        seed=7,
        num_stages=2,
    )
    run_cfg = TrainRunConfig(
        run_name="smoke_ewc",
        method="ewc_online",
        network=NetworkConfig(backbone_name="resnet18", pretrained=False),
        ewc=EwcConfig(variant="online", lambda_ewc=25.0, fisher_samples=8, online_gamma=0.9),
        batch_size=4,
        epochs_per_stage=1,
        use_amp=False,
        seed=7,
    )
    summary, payload = run_incremental_experiment(
        manifest=manifest,
        config=run_cfg,
        output_dir=tmp_path / "out",
    )
    assert len(summary.stages) == 2
    assert (tmp_path / "out" / "metrics.json").exists()
    assert payload["summary"]["peak_storage_bytes"] > 0
