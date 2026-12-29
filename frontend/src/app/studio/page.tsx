"use client";

import { useEffect, useState } from "react";
import { Play, PlusCircle, Terminal } from "lucide-react";
import { API_BASE, apiFetch, CheckpointInfo, DatasetInfo } from "@/lib/api";

export default function StudioPage() {
  const [tab, setTab] = useState<"onboard" | "benchmark">("onboard");
  const [datasets, setDatasets] = useState<DatasetInfo[]>([]);
  const [checkpoints, setCheckpoints] = useState<CheckpointInfo[]>([]);

  // Tab 1: Live Incremental Onboarding state
  const [skuLabel, setSkuLabel] = useState("");
  const [targetCkpt, setTargetCkpt] = useState("");
  const [onboardLambda, setOnboardLambda] = useState(50);
  const [onboardEpochs, setOnboardEpochs] = useState(6);
  const [onboardFiles, setOnboardFiles] = useState<File[]>([]);
  const [onboardBusy, setOnboardBusy] = useState(false);
  const [onboardResult, setOnboardResult] = useState<string>("");

  // Tab 2: Benchmark Experiment Launcher state
  const [datasetId, setDatasetId] = useState("");
  const [runName, setRunName] = useState("custom_ewc_run");
  const [method, setMethod] = useState("ewc_separate");
  const [backbone, setBackbone] = useState("resnet18");
  const [lambdaEwc, setLambdaEwc] = useState(50);
  const [fisherMode, setFisherMode] = useState("sampled");
  const [fisherSamples, setFisherSamples] = useState(512);
  const [epochsPerStage, setEpochsPerStage] = useState(6);
  const [seed, setSeed] = useState(42);
  const [logs, setLogs] = useState<string[]>([]);
  const [running, setRunning] = useState(false);

  const loadContext = () => {
    apiFetch<DatasetInfo[]>("/catalog/datasets").then((ds) => {
      setDatasets(ds);
      if (ds[0] && !datasetId) setDatasetId(String(ds[0].id));
    }).catch(() => {});
    apiFetch<CheckpointInfo[]>("/runs/checkpoints/all").then((cks) => {
      setCheckpoints(cks);
      const act = cks.find((c) => c.is_active) || cks[0];
      if (act && !targetCkpt) setTargetCkpt(String(act.id));
    }).catch(() => {});
  };

  useEffect(() => {
    loadContext();
  }, []);

  const handleOnboard = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!skuLabel.trim() || onboardFiles.length < 3) {
      setOnboardResult("Provide a SKU label and at least 3 product images.");
      return;
    }
    setOnboardBusy(true);
    setOnboardResult("");
    try {
      const form = new FormData();
      form.append("sku_label", skuLabel.trim());
      if (targetCkpt) form.append("checkpoint_id", targetCkpt);
      form.append("lambda_ewc", String(onboardLambda));
      form.append("epochs", String(onboardEpochs));
      onboardFiles.forEach((f) => form.append("files", f));

      const res = await apiFetch<Record<string, unknown>>("/catalog/onboard", {
        method: "POST",
        body: form,
      });
      setOnboardResult(JSON.stringify(res, null, 2));
      loadContext();
    } catch (err) {
      setOnboardResult(err instanceof Error ? err.message : "Onboarding failed");
    } finally {
      setOnboardBusy(false);
    }
  };

  const handleLaunchRun = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!datasetId) return;
    setRunning(true);
    setLogs([`Launching ${runName} (${method}, lambda=${lambdaEwc})...`]);
    try {
      const res = await apiFetch<{ run_id: number }>("/runs", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          dataset_id: Number(datasetId),
          run_name: runName,
          method,
          backbone,
          lambda_ewc: lambdaEwc,
          fisher_mode: fisherMode,
          fisher_samples: fisherSamples,
          epochs_per_stage: epochsPerStage,
          seed,
        }),
      });

      const evtSource = new EventSource(`${API_BASE}/runs/${res.run_id}/stream`);
      evtSource.onmessage = (ev) => {
        try {
          const parsed = JSON.parse(ev.data);
          setLogs((prev) => [...prev.slice(-80), JSON.stringify(parsed)]);
          if (parsed.event === "db_committed" || parsed.event === "run_failed") {
            evtSource.close();
            setRunning(false);
            loadContext();
          }
        } catch {
          // ignore keepalive
        }
      };
      evtSource.onerror = () => {
        evtSource.close();
        setRunning(false);
      };
    } catch (err) {
      setLogs((prev) => [...prev, `Error: ${err instanceof Error ? err.message : "failed"}`]);
      setRunning(false);
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-white">Incremental Training Studio</h1>
          <p className="text-sm text-slate-400">
            Onboard new grocery SKUs onto an active checkpoint or launch controlled multi-stage CIL
            experiments.
          </p>
        </div>

        <div className="flex rounded-xl border border-slate-800 bg-slate-900 p-1">
          <button
            type="button"
            onClick={() => setTab("onboard")}
            className={`rounded-lg px-4 py-1.5 text-sm font-medium ${
              tab === "onboard" ? "bg-emerald-500 text-slate-950" : "text-slate-300"
            }`}
          >
            Live SKU Onboarding
          </button>
          <button
            type="button"
            onClick={() => setTab("benchmark")}
            className={`rounded-lg px-4 py-1.5 text-sm font-medium ${
              tab === "benchmark" ? "bg-emerald-500 text-slate-950" : "text-slate-300"
            }`}
          >
            Run CIL Experiment
          </button>
        </div>
      </div>

      {tab === "onboard" ? (
        <div className="grid gap-6 lg:grid-cols-2">
          <form
            onSubmit={handleOnboard}
            className="rounded-xl border border-slate-800 bg-slate-900/70 p-6 space-y-4"
          >
            <h2 className="text-lg font-semibold text-white">Add New SKU Incrementally (No Replay)</h2>
            <div>
              <label className="block text-xs text-slate-400 mb-1">Base Checkpoint</label>
              <select
                value={targetCkpt}
                onChange={(e) => setTargetCkpt(e.target.value)}
                className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-200"
              >
                {checkpoints.map((c) => (
                  <option key={c.id} value={c.id}>
                    #{c.id} — {c.run_name} (Stage {c.stage_idx}, {c.num_classes} SKUs)
                  </option>
                ))}
              </select>
            </div>
            <div>
              <label className="block text-xs text-slate-400 mb-1">New SKU Name / Class Label</label>
              <input
                type="text"
                placeholder="e.g., Maggi_Masala_70g"
                value={skuLabel}
                onChange={(e) => setSkuLabel(e.target.value)}
                className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white"
              />
            </div>
            <div className="grid grid-cols-2 gap-4">
              <div>
                <label className="block text-xs text-slate-400 mb-1">EWC Penalty (lambda)</label>
                <input
                  type="number"
                  step="any"
                  value={onboardLambda}
                  onChange={(e) => setOnboardLambda(Number(e.target.value))}
                  className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white"
                />
              </div>
              <div>
                <label className="block text-xs text-slate-400 mb-1">Fine-tune Epochs</label>
                <input
                  type="number"
                  min={1}
                  max={50}
                  value={onboardEpochs}
                  onChange={(e) => setOnboardEpochs(Number(e.target.value))}
                  className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white"
                />
              </div>
            </div>
            <div>
              <label className="block text-xs text-slate-400 mb-1">
                Product Training Images (at least 3 images for train/val/test)
              </label>
              <input
                type="file"
                multiple
                accept="image/*"
                onChange={(e) => setOnboardFiles(Array.from(e.target.files || []))}
                className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-slate-300"
              />
              {onboardFiles.length > 0 && (
                <p className="mt-1 text-xs text-emerald-300">{onboardFiles.length} images selected</p>
              )}
            </div>
            <button
              type="submit"
              disabled={onboardBusy}
              className="flex w-full items-center justify-center gap-2 rounded-xl bg-emerald-500 py-2.5 text-sm font-semibold text-slate-950 hover:bg-emerald-400 disabled:opacity-50"
            >
              <PlusCircle className="h-4 w-4" />
              {onboardBusy ? "Running Incremental EWC Update..." : "Onboard New SKU"}
            </button>
          </form>

          <div className="rounded-xl border border-slate-800 bg-slate-950 p-6 space-y-3">
            <h3 className="text-sm font-semibold text-slate-300">Post-Update Evaluation Report</h3>
            <pre className="max-h-96 overflow-auto rounded-lg bg-slate-900 p-4 font-mono text-xs text-emerald-300">
              {onboardResult || "Incremental stage output (A_t, A_old, A_new, Phi_t) will appear here."}
            </pre>
          </div>
        </div>
      ) : (
        <div className="grid gap-6 lg:grid-cols-12">
          <form
            onSubmit={handleLaunchRun}
            className="rounded-xl border border-slate-800 bg-slate-900/70 p-6 space-y-4 lg:col-span-5"
          >
            <h2 className="text-lg font-semibold text-white">Launch Reproducible Experiment</h2>
            <div>
              <label className="block text-xs text-slate-400 mb-1">Dataset</label>
              <select
                value={datasetId}
                onChange={(e) => setDatasetId(e.target.value)}
                className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white"
              >
                {datasets.map((d) => (
                  <option key={d.id} value={d.id}>
                    {d.name} ({d.num_classes} classes, {d.total_images} imgs)
                  </option>
                ))}
              </select>
            </div>
            <div>
              <label className="block text-xs text-slate-400 mb-1">Unique Run Name</label>
              <input
                type="text"
                value={runName}
                onChange={(e) => setRunName(e.target.value)}
                className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white"
              />
            </div>
            <div className="grid grid-cols-2 gap-3">
              <div>
                <label className="block text-xs text-slate-400 mb-1">Method</label>
                <select
                  value={method}
                  onChange={(e) => setMethod(e.target.value)}
                  className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white"
                >
                  <option value="seq_ft">Sequential Fine-Tuning (lambda=0)</option>
                  <option value="ewc_separate">EWC Separate-Pair</option>
                  <option value="ewc_online">EWC Online</option>
                  <option value="ewc_wa">EWC + Weight Alignment</option>
                  <option value="ewc_cosine">EWC + Cosine Head</option>
                  <option value="lwf">LwF Distillation</option>
                  <option value="icarl">iCaRL Exemplar Replay</option>
                  <option value="joint">Joint Upper Bound (Non-CIL)</option>
                </select>
              </div>
              <div>
                <label className="block text-xs text-slate-400 mb-1">Backbone</label>
                <select
                  value={backbone}
                  onChange={(e) => setBackbone(e.target.value)}
                  className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white"
                >
                  <option value="resnet18">ResNet-18</option>
                  <option value="resnet34">ResNet-34</option>
                  <option value="resnet50">ResNet-50</option>
                  <option value="mobilenetv3_large_100">MobileNetV3-Large</option>
                  <option value="convnext_tiny">ConvNeXt-Tiny</option>
                </select>
              </div>
            </div>
            <div className="grid grid-cols-3 gap-3">
              <div>
                <label className="block text-xs text-slate-400 mb-1">Lambda</label>
                <input
                  type="number"
                  step="any"
                  value={lambdaEwc}
                  onChange={(e) => setLambdaEwc(Number(e.target.value))}
                  className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white"
                />
              </div>
              <div>
                <label className="block text-xs text-slate-400 mb-1">Fisher Mode</label>
                <select
                  value={fisherMode}
                  onChange={(e) => setFisherMode(e.target.value)}
                  className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white"
                >
                  <option value="sampled">Sampled (Eq. 2)</option>
                  <option value="empirical">Empirical</option>
                </select>
              </div>
              <div>
                <label className="block text-xs text-slate-400 mb-1">Fisher N</label>
                <input
                  type="number"
                  value={fisherSamples}
                  onChange={(e) => setFisherSamples(Number(e.target.value))}
                  className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white"
                />
              </div>
            </div>
            <div className="grid grid-cols-2 gap-3">
              <div>
                <label className="block text-xs text-slate-400 mb-1">Epochs / Stage</label>
                <input
                  type="number"
                  value={epochsPerStage}
                  onChange={(e) => setEpochsPerStage(Number(e.target.value))}
                  className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white"
                />
              </div>
              <div>
                <label className="block text-xs text-slate-400 mb-1">Random Seed</label>
                <input
                  type="number"
                  value={seed}
                  onChange={(e) => setSeed(Number(e.target.value))}
                  className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white"
                />
              </div>
            </div>

            <button
              type="submit"
              disabled={running}
              className="flex w-full items-center justify-center gap-2 rounded-xl bg-emerald-500 py-2.5 text-sm font-semibold text-slate-950 hover:bg-emerald-400 disabled:opacity-50"
            >
              <Play className="h-4 w-4" />
              {running ? "Training Running..." : "Start Experiment"}
            </button>
          </form>

          <div className="rounded-xl border border-slate-800 bg-slate-950 p-6 lg:col-span-7 flex flex-col">
            <div className="flex items-center gap-2 text-sm font-semibold text-slate-300 mb-3">
              <Terminal className="h-4 w-4 text-emerald-400" />
              Live Stage & Epoch Stream (SSE)
            </div>
            <div className="flex-1 max-h-[420px] overflow-auto rounded-lg bg-slate-900 p-4 font-mono text-xs text-slate-300 space-y-1">
              {logs.length === 0
                ? "Start a benchmark run to observe live stage updates, EWC penalties, and forgetting metrics."
                : logs.map((line, i) => <div key={i}>{line}</div>)}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
