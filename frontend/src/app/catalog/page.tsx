"use client";

import { useEffect, useState } from "react";
import { CheckCircle2, RotateCcw } from "lucide-react";
import { apiFetch, CheckpointInfo, SkuItem } from "@/lib/api";

export default function CatalogPage() {
  const [skus, setSkus] = useState<SkuItem[]>([]);
  const [checkpoints, setCheckpoints] = useState<CheckpointInfo[]>([]);
  const [filterStage, setFilterStage] = useState<string>("all");

  const loadData = () => {
    apiFetch<SkuItem[]>("/catalog/skus").then(setSkus).catch(() => {});
    apiFetch<CheckpointInfo[]>("/runs/checkpoints/all").then(setCheckpoints).catch(() => {});
  };

  useEffect(() => {
    loadData();
  }, []);

  const toggleSku = async (sku: SkuItem) => {
    const next = sku.status === "active" ? "retired" : "active";
    await apiFetch(`/catalog/skus/${sku.id}/status?status=${next}`, { method: "PATCH" });
    loadData();
  };

  const activateCheckpoint = async (id: number) => {
    await apiFetch(`/runs/checkpoints/${id}/activate`, { method: "POST" });
    loadData();
  };

  const stages = Array.from(new Set(skus.map((s) => s.stage_introduced))).sort((a, b) => a - b);
  const filteredSkus =
    filterStage === "all"
      ? skus
      : skus.filter((s) => s.stage_introduced === Number(filterStage));

  return (
    <div className="space-y-8">
      <div>
        <h1 className="text-2xl font-bold text-white">SKU Catalog & Checkpoint Rollback</h1>
        <p className="text-sm text-slate-400">
          Retire discontinued SKUs (Section IX-B) and switch or roll back active stage checkpoints
          safely.
        </p>
      </div>

      {/* Checkpoints Section */}
      <section className="space-y-3">
        <h2 className="text-lg font-semibold text-white">Stage Checkpoint Registry</h2>
        <div className="overflow-x-auto rounded-xl border border-slate-800 bg-slate-900/70">
          <table className="w-full text-left text-xs">
            <thead className="border-b border-slate-800 bg-slate-950/70 text-slate-400 uppercase">
              <tr>
                <th className="px-4 py-3">ID</th>
                <th className="px-4 py-3">Run</th>
                <th className="px-4 py-3">Method</th>
                <th className="px-4 py-3">Stage</th>
                <th className="px-4 py-3">SKUs</th>
                <th className="px-4 py-3">Overall Acc</th>
                <th className="px-4 py-3">Storage</th>
                <th className="px-4 py-3">Action</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/80 text-slate-200">
              {checkpoints.map((c) => (
                <tr key={c.id} className="hover:bg-slate-800/40">
                  <td className="px-4 py-2.5 font-mono">#{c.id}</td>
                  <td className="px-4 py-2.5 font-mono">{c.run_name}</td>
                  <td className="px-4 py-2.5">{c.method}</td>
                  <td className="px-4 py-2.5">Stage {c.stage_idx}</td>
                  <td className="px-4 py-2.5">{c.num_classes}</td>
                  <td className="px-4 py-2.5">{(c.acc_overall * 100).toFixed(2)}%</td>
                  <td className="px-4 py-2.5">
                    {(c.total_storage_bytes / (1024 * 1024)).toFixed(2)} MB
                  </td>
                  <td className="px-4 py-2.5">
                    {c.is_active ? (
                      <span className="inline-flex items-center gap-1 rounded-full bg-emerald-500/15 px-2.5 py-1 text-[11px] font-semibold text-emerald-300">
                        <CheckCircle2 className="h-3.5 w-3.5" />
                        Active
                      </span>
                    ) : (
                      <button
                        type="button"
                        onClick={() => activateCheckpoint(c.id)}
                        className="inline-flex items-center gap-1 rounded-lg border border-slate-700 px-2.5 py-1 text-[11px] font-medium text-slate-300 hover:border-emerald-500 hover:text-emerald-300"
                      >
                        <RotateCcw className="h-3 w-3" />
                        Activate / Rollback
                      </button>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      {/* SKU Registry Section */}
      <section className="space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <h2 className="text-lg font-semibold text-white">
            Product SKUs ({filteredSkus.length})
          </h2>
          <select
            value={filterStage}
            onChange={(e) => setFilterStage(e.target.value)}
            className="rounded-lg border border-slate-700 bg-slate-950 px-3 py-1.5 text-xs text-slate-200"
          >
            <option value="all">All Stages</option>
            {stages.map((s) => (
              <option key={s} value={s}>
                Stage {s}
              </option>
            ))}
          </select>
        </div>

        <div className="overflow-x-auto rounded-xl border border-slate-800 bg-slate-900/70">
          <table className="w-full text-left text-xs">
            <thead className="border-b border-slate-800 bg-slate-950/70 text-slate-400 uppercase">
              <tr>
                <th className="px-4 py-3">SKU Code</th>
                <th className="px-4 py-3">Product Label</th>
                <th className="px-4 py-3">Stage Added</th>
                <th className="px-4 py-3">Images</th>
                <th className="px-4 py-3">Status</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/80 text-slate-200">
              {filteredSkus.map((s) => (
                <tr key={s.id} className="hover:bg-slate-800/40">
                  <td className="px-4 py-2 font-mono">{s.sku_code}</td>
                  <td className="px-4 py-2 font-medium">{s.label}</td>
                  <td className="px-4 py-2">Stage {s.stage_introduced}</td>
                  <td className="px-4 py-2">{s.sample_count}</td>
                  <td className="px-4 py-2">
                    <button
                      type="button"
                      onClick={() => toggleSku(s)}
                      className={`rounded-full px-2.5 py-0.5 text-[11px] font-semibold ${
                        s.status === "active"
                          ? "bg-emerald-500/15 text-emerald-300"
                          : "bg-rose-500/20 text-rose-300"
                      }`}
                    >
                      {s.status}
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}
