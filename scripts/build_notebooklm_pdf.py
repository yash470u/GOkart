"""Build a single visual PDF dossier combining UML diagrams, UI screens, and benchmark plots for NotebookLM."""

from __future__ import annotations

import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT_DIR / "storage" / ".mpl"))

from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.image as mpimg
import matplotlib.pyplot as plt


PACK_DIR = ROOT_DIR / "storage" / "artifacts" / "notebooklm_pack"
ASSETS_DIR = ROOT_DIR / "storage" / "artifacts" / "report_assets"


def add_text_page(pdf: PdfPages, title: str, bullets: list[str]) -> None:
    fig = plt.figure(figsize=(11, 6.2))
    ax = fig.add_axes([0.05, 0.05, 0.9, 0.9])
    ax.axis("off")
    ax.text(0.02, 0.92, title, fontsize=18, fontweight="bold", color="#0f172a", va="top")
    y = 0.80
    for line in bullets:
        ax.text(0.03, y, f"•  {line}", fontsize=11.5, color="#1e293b", va="top", wrap=True)
        y -= 0.105
    pdf.savefig(fig, dpi=200)
    plt.close(fig)


def add_image_page(pdf: PdfPages, caption: str, img_path: Path) -> None:
    if not img_path.exists():
        return
    img = mpimg.imread(str(img_path))
    fig, ax = plt.subplots(figsize=(11, 6.5))
    ax.imshow(img)
    ax.axis("off")
    ax.set_title(caption, fontsize=13, fontweight="bold", pad=10, color="#0f172a")
    fig.tight_layout()
    pdf.savefig(fig, dpi=200)
    plt.close(fig)


def main() -> None:
    PACK_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = PACK_DIR / "GOkart_Visual_Dossier.pdf"

    with PdfPages(pdf_path) as pdf:
        add_text_page(
            pdf,
            "GOkart: Continual Learning for Incremental Grocery Recognition (EWC)",
            [
                "Problem: Retail SKU catalogs grow continuously; retraining from scratch is costly, while plain fine-tuning causes catastrophic forgetting (old-class accuracy drops to 0.48%).",
                "Method: Class-Incremental Learning (no task ID at inference) with Elastic Weight Consolidation (EWC) anchoring key weights via per-sample diagonal Fisher Information.",
                "Architecture: 7-module full-stack system — PyTorch CUDA engine (Modules 1-5), FastAPI + SQLite REST/SSE layer (Module 6), and Next.js interactive web platform (Module 7).",
                "Hardware & Dataset: Trained and benchmarked on NVIDIA RTX 4050 (6 GB VRAM) across 81 fine-grained GroceryStoreDataset classes split into 5 disjoint stages (5,421 images).",
                "Results: Separate EWC (lam=1000) reduces forgetting from 76.52% to 58.73%; Online EWC cuts storage 3.66x (134.7 MB vs 493 MB); iCaRL (200 exemplars) reaches 48.05%.",
            ],
        )

        pages = [
            ("Architecture: System Layers (Modules 1-7)", ASSETS_DIR / "diagrams" / "fig_3_2_system_architecture.png"),
            ("Algorithmic Flow: EWC Incremental Pipeline", ASSETS_DIR / "diagrams" / "fig_3_3_ewc_pipeline.png"),
            ("Runtime Interaction: Sequence Diagram", ASSETS_DIR / "diagrams" / "fig_3_4_sequence_diagram.png"),
            ("Relational Persistence: SQLite ER Schema", ASSETS_DIR / "diagrams" / "fig_3_6_er_diagram.png"),
            ("Results: Cumulative Accuracy Across 5 Stages", ASSETS_DIR / "fig_overall_accuracy.png"),
            ("Results: Stability (A_old) vs. Plasticity (A_new)", ASSETS_DIR / "fig_old_vs_new.png"),
            ("Results: Stability-Plasticity Sensitivity to Lambda", ASSETS_DIR / "fig_lambda_ablation.png"),
            ("Results: Storage Footprint (Model + Fisher + Replay)", ASSETS_DIR / "fig_storage_comparison.png"),
        ]
        for caption, path in pages:
            add_image_page(pdf, caption, path)

    print(f"[ok] Created NotebookLM PDF dossier at {pdf_path}")


if __name__ == "__main__":
    main()
