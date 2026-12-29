"use client";

import { useEffect, useState } from "react";
import { Download } from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { API_BASE, apiFetch, RunComparison } from "@/lib/api";

const LINE_COLORS = [
  "#10b981",
  "#38bdf8",
  "#f59e0b",
  "#f43f5e",
  "#a78bfa",
  "#fb7185",
  "#2dd4bf",
  "#e879f9",
];

export default function ExperimentsPage() {
  const [runs, setRuns] = useState<RunComparison[]>([]);
  const [selectedRunId, setSelectedRunId] = useState<number | null>(null);
  const [cmData, setCmData] = useState<{ classes: string[]; matrix: number[][] } | null>(null);

  useEffect(() => {
    apiFetch<{ runs: RunComparison[] }>("/analytics/comparison")
      .then((data) => {
        setRuns(data.runs);
        const preferred =
          data.runs.find((r) => r.run_name.includes("ewc_sep_lam1000")) ||
          data.runs.find((r) => r.run_name.includes("ewc_sep_lam50")) ||
          data.runs[0];
        if (preferred) setSelectedRunId(preferred.id);
      })
      .catch(() => {});
  }, []);

  useEffect(() => {
    const run = runs.find((r) => r.id === selectedRunId);
    if (!run || run.stages.length === 0) return;
    const finalStage = run.stages[run.stages.length - 1].stage_idx;
    apiFetch<{ classes: string[]; matrix: number[][] }>(
      `/analytics/confusion/${run.id}/${finalStage}`
    )
      .then(setCmData)
      .catch(() => {});
  }, [selectedRunId, runs]);

  // Build stage-indexed series for A_t line chart
  const maxStages = runs.reduce((acc, r) => Math.max(acc, r.stages.length), 0);
  const stageTrajectory = Array.from({ length: maxStages }, (_, idx) => {
    const sIdx = idx + 1;
    const row: Record<string, number | string> = { stage: `Stage ${sIdx}` };
    runs.forEach((r) => {
      const st = r.stages.find((s) => s.stage_idx === sIdx);
      if (st) row[r.run_name] = Number((st.acc_overall * 100).toFixed(2));
    });
    return row;
  });

  // Old vs New & Forgetting bar chart data
  const summaryBars = runs.map((r) => ({
    name: r.run_name.replace(/^.*?_resnet18_s\d+_/, ""),
    oldAcc: Number(((r.final_old_acc || 0) * 100).toFixed(2)),
    newAcc: Number(((r.final_new_acc || 0) * 100).toFixed(2)),
    forgetting: Number(((r.final_forgetting_phi || 0) * 100).toFixed(2)),
    storageMB: Number(((r.peak_storage_bytes || 0) / (1024 * 1024)).toFixed(2)),
  }));

  // Lambda sensitivity series (seq_ft lambda=0 + sampled separate-pair EWC runs)
  const lambdaSeries = runs
    .filter(
      (r) =>
        r.method === "seq_ft" ||
        (r.method === "ewc_separate" && r.fisher_mode === "sampled")
    )
    .sort((a, b) => a.lambda_val - b.lambda_val)
    .map((r) => ({
      lambdaLabel: `λ=${r.lambda_val}`,
      overall: Number(((r.final_overall_acc || 0) * 100).toFixed(2)),
      oldAcc: Number(((r.final_old_acc || 0) * 100).toFixed(2)),
      newAcc: Number(((r.final_new_acc || 0) * 100).toFixed(2)),
    }));

  return (
    <div className="space-y-8">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-white">
            Experimental Benchmarks & Forgetting Analysis
          </h1>
          <p className="text-sm text-slate-400">
            Reproducible Section VII–VIII metrics: cumulative accuracy, old/new separation,
            forgetting Phi_t, storage footprint S, and runtime latency.
          </p>
        </div>
        <a
          href={`${API_BASE}/analytics/export/csv`}
          className="inline-flex items-center gap-2 rounded-xl border border-emerald-500/40 bg-emerald-500/15 px-4 py-2 text-sm font-semibold text-emerald-300 hover:bg-emerald-500/25"
        >
          <Download className="h-4 w-4" />
          Export Benchmark CSV
        </a>
      </div>

      {runs.length === 0 ? (
        <div className="rounded-xl border border-dashed border-slate-800 p-10 text-center text-sm text-slate-400">
          No completed benchmark runs yet. Run{" "}
          <code className="text-emerald-300">scripts/run_benchmark.py</code> or launch one from
          Training Studio.
        </div>
      ) : (
        <>
          <div className="grid gap-6 lg:grid-cols-2">
            {/* Overall Accuracy Trajectory */}
            <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-5">
              <h2 className="mb-4 text-base font-semibold text-white">
                Cumulative Accuracy A_t (%) Across Stages
              </h2>
              <div className="h-72 min-w-0">
                <ResponsiveContainer width="100%" height="100%" minWidth={280}>
                  <LineChart data={stageTrajectory}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                    <XAxis dataKey="stage" stroke="#94a3b8" fontSize={12} />
                    <YAxis stroke="#94a3b8" fontSize={12} domain={[0, 100]} />
                    <Tooltip
                      contentStyle={{ backgroundColor: "#0f172a", borderColor: "#334155" }}
                    />
                    <Legend wrapperStyle={{ fontSize: "11px" }} />
                    {runs.map((r, idx) => (
                      <Line
                        key={r.id}
                        type="monotone"
                        dataKey={r.run_name}
                        stroke={LINE_COLORS[idx % LINE_COLORS.length]}
                        strokeWidth={2}
                        dot={{ r: 3 }}
                        isAnimationActive={false}
                      />
                    ))}
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>

            {/* Old vs New Accuracy Gap */}
            <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-5">
              <h2 className="mb-4 text-base font-semibold text-white">
                Final Stage Stability (A_old) vs. Plasticity (A_new)
              </h2>
              <div className="h-72 min-w-0">
                <ResponsiveContainer width="100%" height="100%" minWidth={280}>
                  <BarChart data={summaryBars}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                    <XAxis dataKey="name" stroke="#94a3b8" fontSize={10} />
                    <YAxis stroke="#94a3b8" fontSize={12} domain={[0, 100]} />
                    <Tooltip
                      contentStyle={{ backgroundColor: "#0f172a", borderColor: "#334155" }}
                    />
                    <Legend wrapperStyle={{ fontSize: "12px" }} />
                    <Bar
                      dataKey="oldAcc"
                      name="Old Classes A_old (%)"
                      fill="#10b981"
                      isAnimationActive={false}
                    />
                    <Bar
                      dataKey="newAcc"
                      name="New Classes A_new (%)"
                      fill="#38bdf8"
                      isAnimationActive={false}
                    />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>

            {/* Forgetting Phi_T */}
            <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-5">
              <h2 className="mb-4 text-base font-semibold text-white">
                Aggregate Forgetting Phi_T (%) — Lower Is Better
              </h2>
              <div className="h-64 min-w-0">
                <ResponsiveContainer width="100%" height="100%" minWidth={280}>
                  <BarChart data={summaryBars}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                    <XAxis dataKey="name" stroke="#94a3b8" fontSize={10} />
                    <YAxis stroke="#94a3b8" fontSize={12} />
                    <Tooltip
                      contentStyle={{ backgroundColor: "#0f172a", borderColor: "#334155" }}
                    />
                    <Bar
                      dataKey="forgetting"
                      name="Forgetting Phi_T (%)"
                      fill="#f43f5e"
                      isAnimationActive={false}
                    />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>

            {/* Storage S comparison */}
            <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-5">
              <h2 className="mb-4 text-base font-semibold text-white">
                Peak Storage Cost S = S_theta + S_F + S_theta* + S_mem (MB)
              </h2>
              <div className="h-64 min-w-0">
                <ResponsiveContainer width="100%" height="100%" minWidth={280}>
                  <BarChart data={summaryBars}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                    <XAxis dataKey="name" stroke="#94a3b8" fontSize={10} />
                    <YAxis stroke="#94a3b8" fontSize={12} />
                    <Tooltip
                      contentStyle={{ backgroundColor: "#0f172a", borderColor: "#334155" }}
                    />
                    <Bar
                      dataKey="storageMB"
                      name="Peak Storage (MB)"
                      fill="#a78bfa"
                      isAnimationActive={false}
                    />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>

          {/* Lambda Sensitivity Chart */}
          {lambdaSeries.length >= 2 && (
            <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-5">
              <h2 className="mb-4 text-base font-semibold text-white">
                Stability-Plasticity Trade-off Across EWC Penalty λ (Separate-Pair, Sampled Fisher)
              </h2>
              <div className="h-72 min-w-0">
                <ResponsiveContainer width="100%" height="100%" minWidth={280}>
                  <LineChart data={lambdaSeries}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                    <XAxis dataKey="lambdaLabel" stroke="#94a3b8" fontSize={12} />
                    <YAxis stroke="#94a3b8" fontSize={12} domain={[0, 100]} />
                    <Tooltip
                      contentStyle={{ backgroundColor: "#0f172a", borderColor: "#334155" }}
                    />
                    <Legend wrapperStyle={{ fontSize: "12px" }} />
                    <Line
                      type="monotone"
                      dataKey="overall"
                      name="Overall A_T (%)"
                      stroke="#f59e0b"
                      strokeWidth={2}
                      dot={{ r: 4 }}
                      isAnimationActive={false}
                    />
                    <Line
                      type="monotone"
                      dataKey="oldAcc"
                      name="Old Classes A_T^old (%)"
                      stroke="#10b981"
                      strokeWidth={2}
                      dot={{ r: 4 }}
                      isAnimationActive={false}
                    />
                    <Line
                      type="monotone"
                      dataKey="newAcc"
                      name="New Classes A_T^new (%)"
                      stroke="#38bdf8"
                      strokeWidth={2}
                      dot={{ r: 4 }}
                      isAnimationActive={false}
                    />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>
          )}

          {/* Summary Benchmark Table */}
          <div className="overflow-x-auto rounded-xl border border-slate-800 bg-slate-900/70">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-slate-800 bg-slate-950/70 text-slate-400 uppercase">
                <tr>
                  <th className="px-4 py-3">Run</th>
                  <th className="px-4 py-3">Method</th>
                  <th className="px-4 py-3">Lambda</th>
                  <th className="px-4 py-3">A_bar</th>
                  <th className="px-4 py-3">A_T</th>
                  <th className="px-4 py-3">A_T^old</th>
                  <th className="px-4 py-3">A_T^new</th>
                  <th className="px-4 py-3">Phi_T</th>
                  <th className="px-4 py-3">Time (s)</th>
                  <th className="px-4 py-3">Storage (MB)</th>
                  <th className="px-4 py-3">Infer (ms)</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/80 text-slate-200">
                {runs.map((r) => (
                  <tr key={r.id} className="hover:bg-slate-800/40">
                    <td className="px-4 py-2.5 font-mono">{r.run_name}</td>
                    <td className="px-4 py-2.5">{r.method}</td>
                    <td className="px-4 py-2.5">{r.lambda_val}</td>
                    <td className="px-4 py-2.5 font-semibold text-emerald-300">
                      {r.avg_incremental_acc !== null
                        ? `${(r.avg_incremental_acc * 100).toFixed(2)}%`
                        : "—"}
                    </td>
                    <td className="px-4 py-2.5">
                      {r.final_overall_acc !== null
                        ? `${(r.final_overall_acc * 100).toFixed(2)}%`
                        : "—"}
                    </td>
                    <td className="px-4 py-2.5">
                      {r.final_old_acc !== null ? `${(r.final_old_acc * 100).toFixed(2)}%` : "—"}
                    </td>
                    <td className="px-4 py-2.5">
                      {r.final_new_acc !== null ? `${(r.final_new_acc * 100).toFixed(2)}%` : "—"}
                    </td>
                    <td className="px-4 py-2.5 text-rose-300">
                      {r.final_forgetting_phi !== null
                        ? `${(r.final_forgetting_phi * 100).toFixed(2)}%`
                        : "—"}
                    </td>
                    <td className="px-4 py-2.5">{r.total_train_sec?.toFixed(1) ?? "—"}</td>
                    <td className="px-4 py-2.5">
                      {r.peak_storage_bytes !== null
                        ? (r.peak_storage_bytes / (1024 * 1024)).toFixed(2)
                        : "—"}
                    </td>
                    <td className="px-4 py-2.5">{r.mean_inference_ms?.toFixed(2) ?? "—"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          {/* Per-Class Accuracy Diagnostic */}
          {cmData && (
            <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-5 space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <h2 className="text-base font-semibold text-white">
                  Final-Stage Confusion Matrix Snapshot
                </h2>
                <select
                  value={selectedRunId ?? ""}
                  onChange={(e) => setSelectedRunId(Number(e.target.value))}
                  className="rounded-lg border border-slate-700 bg-slate-950 px-3 py-1.5 text-xs text-slate-200"
                >
                  {runs.map((r) => (
                    <option key={r.id} value={r.id}>
                      {r.run_name}
                    </option>
                  ))}
                </select>
              </div>
              <p className="text-xs text-slate-400">
                Showing {cmData.classes.length} cumulative SKUs (diagonal entries denote correct
                class predictions).
              </p>
              <div className="max-h-72 overflow-auto">
                <div className="grid gap-1.5 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-5">
                  {cmData.classes.map((cname, idx) => {
                    const row = cmData.matrix[idx] || [];
                    const total = row.reduce((a, b) => a + b, 0);
                    const acc = total > 0 ? ((row[idx] || 0) / total) * 100 : 0;
                    return (
                      <div
                        key={cname}
                        className="rounded-lg border border-slate-800 bg-slate-950/70 px-3 py-2 text-xs"
                      >
                        <div className="truncate font-medium text-slate-200">{cname}</div>
                        <div className="font-mono text-emerald-400">
                          {acc.toFixed(0)}% ({row[idx] || 0}/{total})
                        </div>
                      </div>
                    );
                  })}
                </div>
              </div>
            </div>
          )}
        </>
      )}
    </div>
  );
}
