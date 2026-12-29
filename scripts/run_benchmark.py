"""Reproducible CLI runner for Table V & Table VI GOkart continual learning experiments."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parents[1]
BACKEND_DIR = ROOT_DIR / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.api.catalog import register_manifest_in_db
from app.config import CHECKPOINTS_DIR, DATASETS_DIR
from app.db.database import SessionLocal, init_db
from app.db.models import Checkpoint, ExperimentRun, StageRun
from app.ml.backbone import NetworkConfig
from app.ml.data_pipeline import IncrementalDatasetManifest, build_incremental_manifest
from app.ml.ewc import EwcConfig
from app.ml.trainer import TrainRunConfig, run_incremental_experiment


def persist_run_to_db(db, dataset_id: int, run_cfg: TrainRunConfig, summary, payload: dict, activate: bool = False) -> int:
    existing = db.query(ExperimentRun).filter(ExperimentRun.run_name == run_cfg.run_name).first()
    if existing is not None:
        db.delete(existing)
        db.commit()

    run_row = ExperimentRun(
        dataset_id=dataset_id,
        run_name=run_cfg.run_name,
        method=run_cfg.method,
        backbone=run_cfg.network.backbone_name,
        head_type=run_cfg.network.head_type,
        lambda_val=0.0 if run_cfg.method == "seq_ft" else run_cfg.ewc.lambda_ewc,
        fisher_mode=run_cfg.ewc.fisher_mode,
        fisher_samples=run_cfg.ewc.fisher_samples,
        gamma_decay=run_cfg.ewc.online_gamma,
        epochs_per_stage=run_cfg.epochs_per_stage,
        batch_size=run_cfg.batch_size,
        learning_rate=run_cfg.learning_rate,
        seed=run_cfg.seed,
        status="completed",
        avg_incremental_acc=summary.avg_incremental_acc,
        final_overall_acc=summary.final_overall_acc,
        final_old_acc=summary.final_old_class_acc,
        final_new_acc=summary.final_new_class_acc,
        final_forgetting_phi=summary.final_forgetting_phi,
        total_train_sec=summary.total_train_time_sec,
        peak_storage_bytes=summary.peak_storage_bytes,
        mean_inference_ms=summary.mean_inference_ms_per_image,
        metrics_json_path=str(CHECKPOINTS_DIR / run_cfg.run_name / "metrics.json"),
    )
    db.add(run_row)
    db.flush()

    last_ckpt = None
    for stage_res, ckpt_meta in zip(summary.stages, payload["checkpoints"]):
        sr = StageRun(
            run_id=run_row.id,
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
        ck = Checkpoint(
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
        db.add(ck)
        db.flush()
        last_ckpt = ck

    if activate and last_ckpt is not None:
        db.query(Checkpoint).update({Checkpoint.is_active: False})
        last_ckpt.is_active = True

    db.commit()
    return run_row.id


def main() -> None:
    parser = argparse.ArgumentParser(description="Run GOkart CIL benchmark suite.")
    parser.add_argument("--dataset-name", required=True)
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--license", default="Academic / Research")
    parser.add_argument("--input-format", default="isolated product images")
    parser.add_argument("--initial-classes", type=int, default=21)
    parser.add_argument("--classes-per-stage", type=int, default=15)
    parser.add_argument("--num-stages", type=int, default=5)
    parser.add_argument("--max-classes", type=int, default=None)
    parser.add_argument("--backbone", default="resnet18")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--suite", choices=["core", "full"], default="full")
    args = parser.parse_args()

    init_db()
    db = SessionLocal()

    manifest_path = DATASETS_DIR / f"{args.dataset_name}_seed{args.seed}_manifest.json"
    manifest = build_incremental_manifest(
        root_dir=Path(args.dataset_root),
        dataset_name=args.dataset_name,
        license_name=args.license,
        input_format=args.input_format,
        seed=args.seed,
        initial_classes=args.initial_classes,
        classes_per_stage=args.classes_per_stage,
        num_stages=args.num_stages,
        max_classes=args.max_classes,
    )
    manifest.save(manifest_path)
    ds_row = register_manifest_in_db(db, manifest, manifest_path)

    prefix = f"{args.dataset_name}_{args.backbone}_s{args.seed}"
    configs: list[tuple[TrainRunConfig, bool]] = [
        (
            TrainRunConfig(
                run_name=f"{prefix}_seq_ft",
                method="seq_ft",
                network=NetworkConfig(backbone_name=args.backbone),
                ewc=EwcConfig(variant="none", lambda_ewc=0.0),
                batch_size=args.batch_size,
                epochs_per_stage=args.epochs,
                learning_rate=args.lr,
                seed=args.seed,
            ),
            False,
        ),
        (
            TrainRunConfig(
                run_name=f"{prefix}_ewc_sep_lam50",
                method="ewc_separate",
                network=NetworkConfig(backbone_name=args.backbone),
                ewc=EwcConfig(variant="separate", lambda_ewc=50.0, fisher_mode="sampled", fisher_samples=512),
                batch_size=args.batch_size,
                epochs_per_stage=args.epochs,
                learning_rate=args.lr,
                seed=args.seed,
            ),
            True,
        ),
        (
            TrainRunConfig(
                run_name=f"{prefix}_ewc_online_lam50",
                method="ewc_online",
                network=NetworkConfig(backbone_name=args.backbone),
                ewc=EwcConfig(variant="online", lambda_ewc=50.0, fisher_mode="sampled", fisher_samples=512, online_gamma=0.9),
                batch_size=args.batch_size,
                epochs_per_stage=args.epochs,
                learning_rate=args.lr,
                seed=args.seed,
            ),
            False,
        ),
    ]

    if args.suite == "full":
        # Lambda ablation, Fisher ablation, bias-correction ablation, and contextual baselines
        for lam in (5.0, 250.0, 1000.0, 5000.0):
            configs.append(
                (
                    TrainRunConfig(
                        run_name=f"{prefix}_ewc_sep_lam{int(lam)}",
                        method="ewc_separate",
                        network=NetworkConfig(backbone_name=args.backbone),
                        ewc=EwcConfig(variant="separate", lambda_ewc=lam, fisher_mode="sampled", fisher_samples=512),
                        batch_size=args.batch_size,
                        epochs_per_stage=args.epochs,
                        learning_rate=args.lr,
                        seed=args.seed,
                    ),
                    False,
                )
            )
        configs.extend(
            [
                (
                    TrainRunConfig(
                        run_name=f"{prefix}_ewc_emp_lam50",
                        method="ewc_separate",
                        network=NetworkConfig(backbone_name=args.backbone),
                        ewc=EwcConfig(variant="separate", lambda_ewc=50.0, fisher_mode="empirical", fisher_samples=512),
                        batch_size=args.batch_size,
                        epochs_per_stage=args.epochs,
                        learning_rate=args.lr,
                        seed=args.seed,
                    ),
                    False,
                ),
                (
                    TrainRunConfig(
                        run_name=f"{prefix}_ewc_wa_lam50",
                        method="ewc_wa",
                        network=NetworkConfig(backbone_name=args.backbone),
                        ewc=EwcConfig(variant="separate", lambda_ewc=50.0, fisher_mode="sampled", fisher_samples=512),
                        batch_size=args.batch_size,
                        epochs_per_stage=args.epochs,
                        learning_rate=args.lr,
                        seed=args.seed,
                    ),
                    False,
                ),
                (
                    TrainRunConfig(
                        run_name=f"{prefix}_ewc_cosine_lam50",
                        method="ewc_cosine",
                        network=NetworkConfig(backbone_name=args.backbone, head_type="cosine"),
                        ewc=EwcConfig(variant="separate", lambda_ewc=50.0, fisher_mode="sampled", fisher_samples=512),
                        batch_size=args.batch_size,
                        epochs_per_stage=args.epochs,
                        learning_rate=args.lr,
                        seed=args.seed,
                    ),
                    False,
                ),
                (
                    TrainRunConfig(
                        run_name=f"{prefix}_lwf",
                        method="lwf",
                        network=NetworkConfig(backbone_name=args.backbone),
                        ewc=EwcConfig(variant="none", lambda_ewc=0.0),
                        batch_size=args.batch_size,
                        epochs_per_stage=args.epochs,
                        learning_rate=args.lr,
                        seed=args.seed,
                    ),
                    False,
                ),
                (
                    TrainRunConfig(
                        run_name=f"{prefix}_icarl_b200",
                        method="icarl",
                        network=NetworkConfig(backbone_name=args.backbone),
                        ewc=EwcConfig(variant="none", lambda_ewc=0.0),
                        batch_size=args.batch_size,
                        epochs_per_stage=args.epochs,
                        learning_rate=args.lr,
                        seed=args.seed,
                        replay_budget=200,
                    ),
                    False,
                ),
                (
                    TrainRunConfig(
                        run_name=f"{prefix}_joint_upper",
                        method="joint",
                        network=NetworkConfig(backbone_name=args.backbone),
                        ewc=EwcConfig(variant="none", lambda_ewc=0.0),
                        batch_size=args.batch_size,
                        epochs_per_stage=args.epochs,
                        learning_rate=args.lr,
                        seed=args.seed,
                    ),
                    False,
                ),
            ]
        )

    for cfg, activate in configs:
        print(f"\n=== Running {cfg.run_name} ({cfg.method}) ===")
        out_dir = CHECKPOINTS_DIR / cfg.run_name
        summary, payload = run_incremental_experiment(
            manifest=manifest,
            config=cfg,
            output_dir=out_dir,
            progress_callback=lambda ev: print(
                f"  [stage {ev['stage']}] A_t={ev['overall_acc']:.3f} old={ev['old_class_acc']} new={ev['new_class_acc']:.3f} phi={ev['forgetting_phi']}"
            )
            if ev.get("event") == "stage_end"
            else None,
        )
        persist_run_to_db(db, ds_row.id, cfg, summary, payload, activate=activate)
        print(
            f"  DONE A_bar={summary.avg_incremental_acc:.4f} | "
            f"A_T={summary.final_overall_acc:.4f} | Phi_T={summary.final_forgetting_phi} | "
            f"Time={summary.total_train_time_sec:.1f}s | Peak={summary.peak_storage_bytes / 1e6:.2f} MB"
        )

    db.close()


if __name__ == "__main__":
    main()
