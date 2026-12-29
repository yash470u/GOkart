# GOkart: Continual Learning Platform for Incremental Grocery Product Recognition (EWC)

GOkart is an end-to-end **Class-Incremental Learning (CIL)** system and research benchmark for grocery SKU recognition using **Elastic Weight Consolidation (EWC)**. Built to test stability–plasticity trade-offs without replaying historical product images, GOkart pairs a modular PyTorch CIL engine with a FastAPI + SQLite platform and a Next.js web interface.

## System Modules (Aligned with Report Chapter 4)

1. **Dataset Ingestion & Stage Splitter** (`backend/app/ml/data_pipeline.py`) — Deterministic disjoint class splits ($C_1 \dots C_T$), fixed augmentations, stage-only validation, and cumulative test sets.
2. **Backbone & Expandable Classifier** (`backend/app/ml/backbone.py`) — `timm` pretrained backbones (`resnet18`, `resnet34`, `resnet50`, `mobilenetv3_large_100`, `convnext_tiny`) with incremental classifier row expansion and optional cosine / Weight Alignment (WA) / BiC bias correction.
3. **EWC Consolidation Engine** (`backend/app/ml/ewc.py`) — Per-sample diagonal Fisher estimation (sampled-label Eq. 2 & empirical), Separate-Pair EWC (Eq. 3), and Online EWC with decay $\gamma$ (Eq. 4), leaving newly added classifier rows unpenalized.
4. **Training Controller & Baselines** (`backend/app/ml/trainer.py`, `baselines.py`) — Supports Sequential Fine-Tuning ($\lambda=0$), Separate/Online EWC, LwF Distillation, iCaRL Herding Replay, Weight Alignment, and Joint Upper Bound with AMP FP16 support.
5. **Evaluation & Cost Profiler** (`backend/app/ml/metrics.py`) — Computes $A_t$, $\bar{A}$ (Eq. 5), $A_t^{\text{old}}$, $A_t^{\text{new}}$, forgetting $\Phi_t$ (Eq. 6), exact byte footprint $S = S_\theta + S_F + S_{\theta^*} + S_{\text{mem}}$, wall-clock training time, and inference latency.
6. **FastAPI Service & SQLite Registry** (`backend/app/main.py`, `api/`, `db/`) — REST + SSE live training stream, OOD rejection, decoupled multi-crop shelf classification, checkpoint rollback, and interactive SKU onboarding.
7. **Next.js Web Platform** (`frontend/src/app/`) — Overview, Live SKU Scanner (with side-by-side EWC vs. Baseline comparison), Training Studio, Forgetting Analytics, and Catalog/Rollback UI.

## Quick Start

### 1. Backend (FastAPI on port 8000)
```powershell
& "e:\PROJECTS\mini pro\.venv\Scripts\python.exe" -m uvicorn app.main:app --app-dir "e:\PROJECTS\mini pro\backend" --host 127.0.0.1 --port 8000
```

### 2. Frontend (Next.js on port 3000)
```powershell
cd "e:\PROJECTS\mini pro\frontend"
npm run dev
```

### 3. Prepare Dataset & Run Reproducible Benchmark
```powershell
& "e:\PROJECTS\mini pro\.venv\Scripts\python.exe" "e:\PROJECTS\mini pro\scripts\prepare_dataset.py" --dataset all
& "e:\PROJECTS\mini pro\.venv\Scripts\python.exe" "e:\PROJECTS\mini pro\scripts\run_benchmark.py" --dataset-name grocery_store --dataset-root "e:\PROJECTS\mini pro\storage\datasets\grocery_store" --initial-classes 21 --classes-per-stage 15 --epochs 8 --suite full
& "e:\PROJECTS\mini pro\.venv\Scripts\python.exe" "e:\PROJECTS\mini pro\scripts\export_report_assets.py"
```
