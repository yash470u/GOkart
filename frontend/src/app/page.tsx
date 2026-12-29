"use client";

import Link from "next/link";
import { useEffect, useState } from "react";
import {
  ArrowRight,
  BarChart3,
  Boxes,
  Cpu,
  Database,
  Layers,
  ScanLine,
  ShieldCheck,
} from "lucide-react";
import { apiFetch, OverviewResponse } from "@/lib/api";

export default function WelcomePage() {
  const [overview, setOverview] = useState<OverviewResponse | null>(null);
  const [error, setError] = useState<string>("");

  useEffect(() => {
    apiFetch<OverviewResponse>("/analytics/overview")
      .then(setOverview)
      .catch((err) => setError(err instanceof Error ? err.message : "Backend offline"));
  }, []);

  const active = overview?.active_checkpoint;

  return (
    <div className="space-y-8">
      {/* Hero Banner */}
      <section className="relative overflow-hidden rounded-2xl border border-slate-800 bg-gradient-to-br from-slate-900 via-[#0e1726] to-emerald-950/40 p-8 shadow-2xl">
        <div className="max-w-3xl space-y-4">
          <div className="inline-flex items-center gap-2 rounded-full border border-emerald-500/30 bg-emerald-500/10 px-3 py-1 text-xs font-medium text-emerald-300">
            <ShieldCheck className="h-3.5 w-3.5" />
            Class-Incremental Grocery Recognition • Elastic Weight Consolidation
          </div>
          <h1 className="text-3xl font-bold tracking-tight text-white sm:text-4xl">
            GOkart Continual Learning Platform
          </h1>
          <p className="text-base leading-relaxed text-slate-300">
            Add newly launched grocery stock-keeping units (SKUs) across incremental stages without
            replaying historical product photos—measuring stability on earlier SKUs{" "}
            <code className="rounded bg-slate-800 px-1.5 py-0.5 text-emerald-300">A_old</code>,
            plasticity on newly added SKUs{" "}
            <code className="rounded bg-slate-800 px-1.5 py-0.5 text-emerald-300">A_new</code>,
            catastrophic forgetting{" "}
            <code className="rounded bg-slate-800 px-1.5 py-0.5 text-emerald-300">Phi_t</code>, and
            Fisher storage overhead{" "}
            <code className="rounded bg-slate-800 px-1.5 py-0.5 text-emerald-300">S_theta + S_F + S_theta*</code>.
          </p>

          <div className="flex flex-wrap gap-3 pt-2">
            <Link
              href="/recognize"
              className="inline-flex items-center gap-2 rounded-xl bg-emerald-500 px-5 py-2.5 text-sm font-semibold text-slate-950 transition hover:bg-emerald-400"
            >
              <ScanLine className="h-4 w-4" />
              Open Live SKU Scanner
              <ArrowRight className="h-4 w-4" />
            </Link>
            <Link
              href="/studio"
              className="inline-flex items-center gap-2 rounded-xl border border-slate-700 bg-slate-900/90 px-5 py-2.5 text-sm font-semibold text-slate-200 transition hover:border-emerald-500/50 hover:text-white"
            >
              <Layers className="h-4 w-4 text-emerald-400" />
              Onboard New SKUs
            </Link>
            <Link
              href="/experiments"
              className="inline-flex items-center gap-2 rounded-xl border border-slate-700 bg-slate-900/90 px-5 py-2.5 text-sm font-semibold text-slate-200 transition hover:border-emerald-500/50 hover:text-white"
            >
              <BarChart3 className="h-4 w-4 text-sky-400" />
              Inspect Benchmarks
            </Link>
          </div>
        </div>
      </section>

      {error && (
        <div className="rounded-xl border border-amber-500/30 bg-amber-500/10 p-4 text-sm text-amber-200">
          Backend API unreachable ({error}). Start FastAPI on port 8000 to view live telemetry.
        </div>
      )}

      {/* Telemetry KPI Grid */}
      <section className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-5">
          <div className="flex items-center justify-between text-xs font-medium text-slate-400">
            <span>REGISTERED SKUs</span>
            <Boxes className="h-4 w-4 text-emerald-400" />
          </div>
          <p className="mt-2 text-2xl font-bold text-white">
            {overview?.counts.active_skus ?? "—"}
            <span className="ml-1.5 text-xs font-normal text-slate-400">
              / {overview?.counts.skus ?? 0} total
            </span>
          </p>
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-5">
          <div className="flex items-center justify-between text-xs font-medium text-slate-400">
            <span>COMPLETED EXPERIMENTS</span>
            <Database className="h-4 w-4 text-sky-400" />
          </div>
          <p className="mt-2 text-2xl font-bold text-white">
            {overview?.counts.completed_runs ?? "—"}
          </p>
          <p className="mt-1 text-xs text-slate-400">
            {overview?.counts.checkpoints ?? 0} stage checkpoints saved
          </p>
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-5">
          <div className="flex items-center justify-between text-xs font-medium text-slate-400">
            <span>ACTIVE MODEL ACCURACY</span>
            <ShieldCheck className="h-4 w-4 text-emerald-400" />
          </div>
          <p className="mt-2 text-2xl font-bold text-white">
            {active ? `${(active.acc_overall * 100).toFixed(1)}%` : "—"}
          </p>
          <p className="mt-1 text-xs text-slate-400">
            {active
              ? `${active.method} • Stage ${active.stage_idx} (${active.num_classes} SKUs)`
              : "No active checkpoint"}
          </p>
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-5">
          <div className="flex items-center justify-between text-xs font-medium text-slate-400">
            <span>COMPUTE BACKEND</span>
            <Cpu className="h-4 w-4 text-violet-400" />
          </div>
          <p className="mt-2 text-base font-bold leading-snug text-white">
            {overview?.hardware.cuda_available ? overview.hardware.gpu_name : "CPU Mode"}
          </p>
          <p className="mt-1 text-xs text-slate-400">
            PyTorch {overview?.hardware.torch_version ?? "—"}
          </p>
        </div>
      </section>

      {/* Core EWC Formulation & Workflow Summary */}
      <section className="grid gap-6 lg:grid-cols-2">
        <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-6 space-y-3">
          <h2 className="text-lg font-semibold text-white">EWC Regularization Objective</h2>
          <p className="text-sm text-slate-300">
            At stage <span className="font-mono text-emerald-300">t</span>, the classifier head expands
            for new SKUs <span className="font-mono text-emerald-300">C_t</span> without task IDs at
            inference, anchoring parameters important to earlier SKUs via diagonal Fisher precision:
          </p>
          <div className="rounded-lg border border-slate-800 bg-slate-950 p-4 font-mono text-sm text-emerald-300">
            L(theta) = L_new(theta) + (lambda / 2) * sum_i F_k,i * (theta_i - theta*_k,i)^2
          </div>
          <div className="grid grid-cols-3 gap-3 pt-2 text-xs text-slate-400">
            <div className="rounded-lg bg-slate-950/70 p-3">
              <div className="font-semibold text-slate-200">No Image Replay</div>
              Retains only (theta*, F) rather than raw historical photos.
            </div>
            <div className="rounded-lg bg-slate-950/70 p-3">
              <div className="font-semibold text-slate-200">Separate & Online</div>
              Supports per-stage pairs and decaying online Fisher F_k.
            </div>
            <div className="rounded-lg bg-slate-950/70 p-3">
              <div className="font-semibold text-slate-200">Unbiased Reporting</div>
              Tracks A_old vs. A_new to detect classifier magnitude bias.
            </div>
          </div>
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-6 space-y-3">
          <h2 className="text-lg font-semibold text-white">Active Production Checkpoint</h2>
          {active ? (
            <div className="space-y-3 text-sm">
              <div className="flex items-center justify-between border-b border-slate-800 pb-2">
                <span className="text-slate-400">Run Identifier</span>
                <span className="font-mono text-white">{active.run_name}</span>
              </div>
              <div className="flex items-center justify-between border-b border-slate-800 pb-2">
                <span className="text-slate-400">Old vs. New Accuracy</span>
                <span className="font-mono text-emerald-300">
                  {active.acc_old !== null ? `${(active.acc_old * 100).toFixed(1)}%` : "N/A"} old /{" "}
                  {(active.acc_new * 100).toFixed(1)}% new
                </span>
              </div>
              <div className="flex items-center justify-between border-b border-slate-800 pb-2">
                <span className="text-slate-400">Aggregate Forgetting Phi_t</span>
                <span className="font-mono text-amber-300">
                  {active.forgetting_phi !== null
                    ? `${(active.forgetting_phi * 100).toFixed(2)}%`
                    : "Stage 1"}
                </span>
              </div>
              <div className="flex items-center justify-between">
                <span className="text-slate-400">Total Model + EWC State Size</span>
                <span className="font-mono text-slate-200">
                  {(active.total_storage_bytes / (1024 * 1024)).toFixed(2)} MB
                </span>
              </div>
            </div>
          ) : (
            <p className="text-sm text-slate-400">
              No checkpoint activated yet. Head to{" "}
              <Link href="/studio" className="text-emerald-400 underline">
                Training Studio
              </Link>{" "}
              or run the benchmark script to train and activate an EWC model.
            </p>
          )}
        </div>
      </section>
    </div>
  );
}
