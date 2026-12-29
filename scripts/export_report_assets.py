"""Generate publication-quality charts and tables from SQLite benchmark results."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT_DIR / "storage" / ".mpl"))

import matplotlib.pyplot as plt
import numpy as np

BACKEND_DIR = ROOT_DIR / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import ARTIFACTS_DIR
from app.db.database import SessionLocal
from app.db.models import ExperimentRun


def export_all_report_assets(dataset_id: int | None = None) -> Path:
    out_dir = ARTIFACTS_DIR / "report_assets"
    out_dir.mkdir(parents=True, exist_ok=True)

    db = SessionLocal()
    q = db.query(ExperimentRun).filter(ExperimentRun.status == "completed")
    if dataset_id is not None:
        q = q.filter(ExperimentRun.dataset_id == dataset_id)
    runs = q.order_by(ExperimentRun.id.asc()).all()

    if not runs:
        db.close()
        raise RuntimeError("No completed runs in database to export.")

    plt.style.use("seaborn-v0_8-whitegrid")

    # 1. Stage-wise Overall Accuracy A_t
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    all_stages = sorted({s.stage_idx for r in runs for s in r.stages})
    for r in runs:
        xs = [s.stage_idx for s in r.stages]
        ys = [s.acc_overall * 100.0 for s in r.stages]
        short_lbl = r.run_name.replace("grocery_store_resnet18_s42_", "")
        ax.plot(xs, ys, marker="o", linewidth=2, label=short_lbl)
    ax.set_xticks(all_stages)
    ax.set_xlabel("Incremental Stage t")
    ax.set_ylabel("Cumulative Accuracy A_t (%)")
    ax.set_title("Class-Incremental Accuracy Across Stages")
    ax.legend(fontsize=8, bbox_to_anchor=(1.02, 1), loc="upper left", frameon=True)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_overall_accuracy.png", dpi=240, bbox_inches="tight")
    plt.close(fig)

    # 2. Old-class vs New-class Accuracy Gap (Final Stage)
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    names = [r.run_name.replace("grocery_store_resnet18_s42_", "") for r in runs]
    old_vals = [(r.final_old_acc or 0.0) * 100.0 for r in runs]
    new_vals = [(r.final_new_acc or 0.0) * 100.0 for r in runs]
    x = np.arange(len(names))
    w = 0.36
    ax.bar(x - w / 2, old_vals, w, label="Old Classes (A_T^old)")
    ax.bar(x + w / 2, new_vals, w, label="New Classes (A_T^new)")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Stability vs. Plasticity at Final Stage (Classifier Imbalance)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "fig_old_vs_new.png", dpi=240)
    plt.close(fig)

    # 3. Forgetting Phi_t & Storage Footprint S
    fig, ax = plt.subplots(figsize=(9, 4.8))
    phi_vals = [(r.final_forgetting_phi or 0.0) * 100.0 for r in runs]
    ax.bar(x, phi_vals, color="#d9534f")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("Forgetting Phi_T (%)")
    ax.set_title("Catastrophic Forgetting Comparison (Lower is Better)")
    fig.tight_layout()
    fig.savefig(out_dir / "fig_forgetting.png", dpi=240)
    plt.close(fig)

    # 3b. Lambda Sensitivity Curve (Separate-pair EWC)
    lam_runs = [
        r for r in runs if r.method in ("seq_ft", "ewc_separate") and r.fisher_mode == "sampled"
    ]
    lam_runs.sort(key=lambda r: r.lambda_val)
    if len(lam_runs) >= 3:
        fig, ax = plt.subplots(figsize=(8, 4.8))
        l_labels = [str(int(r.lambda_val)) if r.lambda_val == int(r.lambda_val) else str(r.lambda_val) for r in lam_runs]
        lx = np.arange(len(l_labels))
        ax.plot(lx, [(r.final_overall_acc or 0.0) * 100.0 for r in lam_runs], marker="o", linewidth=2, label="Overall A_T (%)")
        ax.plot(lx, [(r.final_old_acc or 0.0) * 100.0 for r in lam_runs], marker="s", linewidth=2, label="Old Classes A_T^old (%)")
        ax.plot(lx, [(r.final_new_acc or 0.0) * 100.0 for r in lam_runs], marker="^", linewidth=2, label="New Classes A_T^new (%)")
        ax.set_xticks(lx)
        ax.set_xticklabels([f"lam={lbl}" for lbl in l_labels])
        ax.set_ylabel("Accuracy (%)")
        ax.set_title("Stability-Plasticity Sensitivity to EWC Coefficient Lambda")
        ax.legend()
        fig.tight_layout()
        fig.savefig(out_dir / "fig_lambda_ablation.png", dpi=240)
        plt.close(fig)

    # 3c. Peak Storage Breakdown S = S_theta + S_F + S_theta* + S_mem
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    s_model = [((r.stages[-1].checkpoint.size_model_bytes if r.stages and r.stages[-1].checkpoint else 0) / 1e6) for r in runs]
    s_ewc = [
        (
            ((r.stages[-1].checkpoint.size_fisher_bytes + r.stages[-1].checkpoint.size_anchor_bytes)
             if r.stages and r.stages[-1].checkpoint else 0)
            / 1e6
        )
        for r in runs
    ]
    s_mem = [((r.stages[-1].checkpoint.size_replay_bytes if r.stages and r.stages[-1].checkpoint else 0) / 1e6) for r in runs]
    ax.bar(x, s_model, label="Model S_theta (MB)", color="#4c78a8")
    ax.bar(x, s_ewc, bottom=s_model, label="EWC State S_F + S_theta* (MB)", color="#54a24b")
    bot2 = [a + b for a, b in zip(s_model, s_ewc)]
    ax.bar(x, s_mem, bottom=bot2, label="Replay Buffer S_mem (MB)", color="#e45756")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=30, ha="right", fontsize=8)
    max_s = max([a + b + c for a, b, c in zip(s_model, s_ewc, s_mem)] + [1.0])
    ax.set_ylim(0, max_s * 1.15)
    ax.set_ylabel("Peak Storage (MB)")
    ax.set_title("Total Storage Overhead Comparison")
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", frameon=True)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_storage_comparison.png", dpi=240, bbox_inches="tight")
    plt.close(fig)

    # 4. Markdown Benchmark Table matching Table V / Section VIII
    md_lines = [
        "| Run | Method | Lambda | Fisher | A_bar (%) | A_T (%) | A_T^old (%) | A_T^new (%) | Phi_T (%) | Time (s) | Storage (MB) | Infer (ms/img) |",
        "| :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in runs:
        md_lines.append(
            f"| {r.run_name} | {r.method} | {r.lambda_val:g} | {r.fisher_mode} | "
            f"{(r.avg_incremental_acc or 0)*100:.2f} | {(r.final_overall_acc or 0)*100:.2f} | "
            f"{(r.final_old_acc or 0)*100:.2f} | {(r.final_new_acc or 0)*100:.2f} | "
            f"{(r.final_forgetting_phi or 0)*100:.2f} | {r.total_train_sec or 0:.1f} | "
            f"{(r.peak_storage_bytes or 0)/1e6:.2f} | {r.mean_inference_ms or 0:.2f} |"
        )
    (out_dir / "benchmark_table.md").write_text("\n".join(md_lines), encoding="utf-8")

    tex_lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Measured Continual Learning Results on GroceryStoreDataset (81 Classes, 5 Stages, ResNet-18)}",
        "\\begin{tabular}{lrrrrrrrr}",
        "\\hline",
        "Run & $\\lambda$ & $\\bar{A}$ (\\%) & $A_T$ (\\%) & $A_T^{\\text{old}}$ (\\%) & $A_T^{\\text{new}}$ (\\%) & $\\Phi_T$ (\\%) & $T$ (s) & $S$ (MB) \\\\",
        "\\hline",
    ]
    for r in runs:
        short = r.run_name.replace("_", "\\_")
        tex_lines.append(
            f"{short} & {r.lambda_val:g} & {(r.avg_incremental_acc or 0)*100:.2f} & "
            f"{(r.final_overall_acc or 0)*100:.2f} & {(r.final_old_acc or 0)*100:.2f} & "
            f"{(r.final_new_acc or 0)*100:.2f} & {(r.final_forgetting_phi or 0)*100:.2f} & "
            f"{r.total_train_sec or 0:.1f} & {(r.peak_storage_bytes or 0)/1e6:.2f} \\\\"
        )
    tex_lines.extend(["\\hline", "\\end{tabular}", "\\end{table}"])
    (out_dir / "benchmark_table.tex").write_text("\n".join(tex_lines), encoding="utf-8")

    (out_dir / "benchmark_summary.json").write_text(
        json.dumps([line for line in md_lines], indent=2), encoding="utf-8"
    )
    db.close()
    print(f"[ok] Exported report assets to {out_dir}")
    return out_dir


if __name__ == "__main__":
    export_all_report_assets()
