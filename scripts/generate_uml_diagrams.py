"""Generate crisp 300-DPI architectural and UML diagrams (Figures 3.1-3.6 for major.doc)."""

from __future__ import annotations

import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT_DIR / "storage" / ".mpl"))

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches


OUT_DIR = ROOT_DIR / "storage" / "artifacts" / "report_assets" / "diagrams"


def _box(ax, x, y, w, h, title, subtitle="", fc="#f8fafc", ec="#1e293b", title_color="#0f172a"):
    patch = mpatches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.0,rounding_size=0.02",
        facecolor=fc,
        edgecolor=ec,
        linewidth=1.6,
    )
    ax.add_patch(patch)
    if subtitle:
        ax.text(x + w / 2, y + h * 0.64, title, ha="center", va="center", fontsize=9.5, fontweight="bold", color=title_color)
        ax.text(x + w / 2, y + h * 0.30, subtitle, ha="center", va="center", fontsize=7.8, color="#475569")
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=9.5, fontweight="bold", color=title_color)


def _arrow(ax, x1, y1, x2, y2, label="", color="#334155", dx=0.0, dy=0.02):
    ax.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops=dict(arrowstyle="-|>", color=color, lw=1.4, shrinkA=1, shrinkB=1),
    )
    if label:
        ax.text(
            (x1 + x2) / 2 + dx,
            (y1 + y2) / 2 + dy,
            label,
            ha="center",
            va="center",
            fontsize=7.8,
            color=color,
            bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.85),
        )


def _setup_canvas(title: str, w=11, h=6.5):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title(title, fontsize=12, fontweight="bold", pad=12, color="#0f172a")
    return fig, ax


def make_fig_3_1_use_case():
    fig, ax = _setup_canvas("Figure 3.1: Use Case Diagram of GOkart")
    # System boundary
    boundary = mpatches.Rectangle((0.23, 0.08), 0.56, 0.84, fill=False, edgecolor="#0f766e", linewidth=1.8, linestyle="--")
    ax.add_patch(boundary)
    ax.text(0.51, 0.94, "GOkart Continual Learning Platform", ha="center", fontsize=10, fontweight="bold", color="#0f766e")

    # Actors
    _box(ax, 0.03, 0.65, 0.15, 0.14, "Store Operator", "Checkout / Scan", fc="#ecfdf5", ec="#059669")
    _box(ax, 0.03, 0.25, 0.15, 0.14, "Catalog Admin", "SKU Onboarding", fc="#eff6ff", ec="#2563eb")
    _box(ax, 0.83, 0.45, 0.15, 0.14, "ML Researcher", "Ablation & Eval", fc="#fef3c7", ec="#d97706")

    # Use cases
    ucs = [
        (0.32, 0.77, "UC1: Live SKU Classification & OOD Check"),
        (0.32, 0.64, "UC2: Baseline vs. EWC Side-by-Side Compare"),
        (0.32, 0.51, "UC3: Onboard New SKU Stage (No Replay)"),
        (0.32, 0.38, "UC4: Checkpoint Rollback & SKU Retirement"),
        (0.32, 0.25, "UC5: Run EWC / Baseline Benchmark Suite"),
        (0.32, 0.12, "UC6: Export Forgetting, Accuracy & Cost Reports"),
    ]
    for x, y, lbl in ucs:
        el = mpatches.Ellipse((x + 0.19, y + 0.04), 0.44, 0.085, facecolor="#ffffff", edgecolor="#334155", lw=1.3)
        ax.add_patch(el)
        ax.text(x + 0.19, y + 0.04, lbl, ha="center", va="center", fontsize=8.3, color="#0f172a")

    _arrow(ax, 0.18, 0.74, 0.29, 0.81)
    _arrow(ax, 0.18, 0.70, 0.29, 0.68)
    _arrow(ax, 0.18, 0.34, 0.29, 0.55)
    _arrow(ax, 0.18, 0.30, 0.29, 0.42)
    _arrow(ax, 0.83, 0.52, 0.73, 0.29)
    _arrow(ax, 0.83, 0.49, 0.73, 0.16)
    _arrow(ax, 0.83, 0.55, 0.73, 0.68)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_3_1_use_case.png", dpi=240)
    plt.close(fig)


def make_fig_3_2_system_arch():
    fig, ax = _setup_canvas("Figure 3.2: System Architecture of GOkart")
    _box(ax, 0.05, 0.76, 0.90, 0.16, "Module 7: Next.js Web Platform (Port 3000)", "Overview | Live Scanner | Onboarding Studio | Forgetting Analytics | Catalog & Rollback", fc="#ecfdf5", ec="#059669")
    _box(ax, 0.05, 0.52, 0.90, 0.16, "Module 6: FastAPI REST & SSE Service Layer (Port 8000)", "/api/catalog | /api/runs + SSE Stream | /api/predict + OOD & Crops | /api/analytics", fc="#eff6ff", ec="#2563eb")
    _box(ax, 0.05, 0.25, 0.28, 0.18, "M1 & M2: Data & Model", "Disjoint Stages C_t\nBackbone + Expandable Head", fc="#f8fafc", ec="#475569")
    _box(ax, 0.36, 0.25, 0.28, 0.18, "M3: EWC Consolidator", "Diagonal Fisher F_t\nSeparate & Online Penalty", fc="#fef3c7", ec="#d97706")
    _box(ax, 0.67, 0.25, 0.28, 0.18, "M4 & M5: Trainer & Metrics", "AMP FP16, Baselines\nA_t, A_old, A_new, Phi_t, S", fc="#fdf2f8", ec="#be185d")
    _box(ax, 0.12, 0.04, 0.34, 0.13, "SQLite Relational Database", "Datasets, SKUs, Runs, Stages, Logs", fc="#f1f5f9", ec="#334155")
    _box(ax, 0.54, 0.04, 0.34, 0.13, "Artifact & Checkpoint Store", "model.pt, ewc_state.pt, CSV/PNG", fc="#f1f5f9", ec="#334155")

    _arrow(ax, 0.50, 0.76, 0.50, 0.68, "HTTP JSON / SSE", dx=0.08, dy=0.0)
    _arrow(ax, 0.20, 0.52, 0.19, 0.43)
    _arrow(ax, 0.50, 0.52, 0.50, 0.43)
    _arrow(ax, 0.80, 0.52, 0.81, 0.43)
    _arrow(ax, 0.29, 0.25, 0.29, 0.17)
    _arrow(ax, 0.71, 0.25, 0.71, 0.17)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_3_2_system_architecture.png", dpi=240)
    plt.close(fig)


def make_fig_3_3_ewc_pipeline():
    fig, ax = _setup_canvas("Figure 3.3: EWC Incremental Learning Pipeline Architecture")
    _box(ax, 0.04, 0.60, 0.22, 0.22, "Stage 1 Training", "Initial SKUs C_1\nCross-Entropy Loss", fc="#ecfdf5", ec="#059669")
    _box(ax, 0.35, 0.60, 0.26, 0.22, "Fisher Estimation", "Per-Sample Gradient^2\nStore (theta*, F)", fc="#fef3c7", ec="#d97706")
    _box(ax, 0.70, 0.60, 0.26, 0.22, "Stage t > 1 Arrives", "New SKUs C_t\nExpand Head (+|C_t| rows)", fc="#eff6ff", ec="#2563eb")
    _box(ax, 0.70, 0.20, 0.26, 0.24, "EWC Regularized Train", "L_new + (lam/2) sum F(theta-theta*)^2\nNew Rows Unpenalized", fc="#fdf2f8", ec="#be185d")
    _box(ax, 0.35, 0.20, 0.26, 0.24, "Cumulative Eval (C_1:t)", "No Task ID\nReport A_old, A_new, Phi_t", fc="#f1f5f9", ec="#334155")
    _box(ax, 0.04, 0.20, 0.22, 0.24, "Consolidation Update", "Separate Pairs OR\nOnline F_k = gamma*F_k-1 + F_k", fc="#ecfeff", ec="#0891b2")

    _arrow(ax, 0.26, 0.71, 0.35, 0.71)
    _arrow(ax, 0.61, 0.71, 0.70, 0.71)
    _arrow(ax, 0.83, 0.60, 0.83, 0.44)
    _arrow(ax, 0.70, 0.32, 0.61, 0.32)
    _arrow(ax, 0.35, 0.32, 0.26, 0.32)
    _arrow(ax, 0.26, 0.40, 0.70, 0.62, "Next Stage t+1")

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_3_3_ewc_pipeline.png", dpi=240)
    plt.close(fig)


def make_fig_3_4_sequence():
    fig, ax = _setup_canvas("Figure 3.4: Sequence Diagram of Incremental Training & Live Inference", w=11, h=7)
    actors = [
        (0.10, "User / UI"),
        (0.30, "FastAPI Server"),
        (0.50, "M4 Trainer"),
        (0.70, "M3 EWC Module"),
        (0.90, "DB & Store"),
    ]
    for x, name in actors:
        _box(ax, x - 0.075, 0.86, 0.15, 0.08, name, fc="#eff6ff", ec="#1d4ed8")
        ax.plot([x, x], [0.06, 0.86], linestyle="--", color="#94a3b8", lw=1.1)

    steps = [
        (0.79, 0.10, 0.30, "1. POST /api/runs (method, lambda)"),
        (0.71, 0.30, 0.50, "2. Spawn CIL stage loop (t = 1..T)"),
        (0.63, 0.50, 0.70, "3. Request EWC penalty on old weights"),
        (0.55, 0.70, 0.50, "4. Return quadratic penalty (Eq. 3)"),
        (0.47, 0.50, 0.70, "5. Estimate diagonal Fisher F_t on D_t"),
        (0.39, 0.50, 0.90, "6. Save checkpoint, theta*, F_t, metrics"),
        (0.31, 0.30, 0.10, "7. Stream SSE stage progress & metrics"),
        (0.21, 0.10, 0.30, "8. POST /api/predict (grocery image)"),
        (0.13, 0.30, 0.90, "9. Load active model & classify C_1:t"),
        (0.08, 0.30, 0.10, "10. Top-K SKUs, OOD status, latency ms"),
    ]
    for y, x1, x2, lbl in steps:
        _arrow(ax, x1, y, x2, y, lbl, color="#0f172a", dy=0.025)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_3_4_sequence_diagram.png", dpi=240)
    plt.close(fig)


def make_fig_3_5_activity():
    fig, ax = _setup_canvas("Figure 3.5: Activity Diagram of User Interaction")
    _box(ax, 0.36, 0.84, 0.28, 0.10, "1. Open GOkart Overview", "Verify GPU & Active Stage", fc="#ecfdf5", ec="#059669")
    _box(ax, 0.05, 0.56, 0.26, 0.14, "2A. Live SKU Scanner", "Upload / Webcam / Shelf Crop\nCompare EWC vs. Baseline", fc="#eff6ff", ec="#2563eb")
    _box(ax, 0.37, 0.56, 0.26, 0.14, "2B. SKU Onboarding Studio", "Upload New SKU Images\nRun EWC Incremental Update", fc="#fef3c7", ec="#d97706")
    _box(ax, 0.69, 0.56, 0.26, 0.14, "2C. Benchmark Analytics", "Inspect A_t, A_old/A_new, Phi_t\nLambda & Storage Charts", fc="#fdf2f8", ec="#be185d")
    _box(ax, 0.05, 0.26, 0.26, 0.14, "OOD & Retirement Check", "Flag Confidence < Threshold\nor Retired SKUs", fc="#f8fafc", ec="#475569")
    _box(ax, 0.37, 0.26, 0.26, 0.14, "Catalog & Rollback", "Activate Safe Checkpoint\nor Toggle SKU Status", fc="#f8fafc", ec="#475569")
    _box(ax, 0.69, 0.26, 0.26, 0.14, "Export Report Assets", "Download CSV, LaTeX & Plots", fc="#f8fafc", ec="#475569")

    _arrow(ax, 0.42, 0.84, 0.18, 0.70)
    _arrow(ax, 0.50, 0.84, 0.50, 0.70)
    _arrow(ax, 0.58, 0.84, 0.82, 0.70)
    _arrow(ax, 0.18, 0.56, 0.18, 0.40)
    _arrow(ax, 0.50, 0.56, 0.50, 0.40)
    _arrow(ax, 0.82, 0.56, 0.82, 0.40)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_3_5_activity_diagram.png", dpi=240)
    plt.close(fig)


def make_fig_3_6_er():
    fig, ax = _setup_canvas("Figure 3.6: Entity Relationship Diagram of GOkart", w=11, h=6.8)
    _box(ax, 0.05, 0.68, 0.24, 0.22, "DATASETS", "PK id | name | version\nlicense | num_classes | manifest", fc="#eff6ff", ec="#1d4ed8")
    _box(ax, 0.05, 0.22, 0.24, 0.22, "SKU_CLASSES", "PK id | FK dataset_id\nsku_code | label | stage | status", fc="#ecfdf5", ec="#059669")
    _box(ax, 0.38, 0.68, 0.26, 0.22, "EXPERIMENT_RUNS", "PK id | FK dataset_id | method\nlambda | fisher_mode | A_bar | Phi_T", fc="#fef3c7", ec="#d97706")
    _box(ax, 0.38, 0.22, 0.26, 0.22, "STAGE_RUNS", "PK id | FK run_id | stage_idx\nacc_overall | acc_old | acc_new | phi", fc="#fdf2f8", ec="#be185d")
    _box(ax, 0.72, 0.55, 0.24, 0.24, "CHECKPOINTS", "PK id | FK stage_run_id\nweights | fisher | anchor | active", fc="#ecfeff", ec="#0891b2")
    _box(ax, 0.72, 0.14, 0.24, 0.22, "PREDICTION_LOGS", "PK id | FK checkpoint_id\ntop1_sku | conf | ood | infer_ms", fc="#f1f5f9", ec="#334155")

    _arrow(ax, 0.17, 0.68, 0.17, 0.44, "1 : N", dx=0.035, dy=0.0)
    _arrow(ax, 0.29, 0.79, 0.38, 0.79, "1 : N", dy=0.025)
    _arrow(ax, 0.51, 0.68, 0.51, 0.44, "1 : N", dx=0.035, dy=0.0)
    _arrow(ax, 0.64, 0.36, 0.72, 0.62, "1 : 1", dx=-0.025, dy=0.02)
    _arrow(ax, 0.84, 0.55, 0.84, 0.36, "1 : N", dx=0.035, dy=0.0)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_3_6_er_diagram.png", dpi=240)
    plt.close(fig)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    make_fig_3_1_use_case()
    make_fig_3_2_system_arch()
    make_fig_3_3_ewc_pipeline()
    make_fig_3_4_sequence()
    make_fig_3_5_activity()
    make_fig_3_6_er()
    print(f"[ok] Generated 6 UML/Architecture diagrams in {OUT_DIR}")


if __name__ == "__main__":
    main()
