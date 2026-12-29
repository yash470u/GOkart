"use client";

import { useEffect, useRef, useState } from "react";
import { AlertTriangle, Camera, CheckCircle2, Grid, ScanLine, Upload } from "lucide-react";
import { API_BASE, apiFetch, CheckpointInfo, SinglePredictionResult } from "@/lib/api";

interface CropResult {
  crop: { crop_idx: number; source: string; box_px: number[] };
  prediction: SinglePredictionResult;
}

interface SampleImageItem {
  filename: string;
  url: string;
}

export default function RecognizePage() {
  const [checkpoints, setCheckpoints] = useState<CheckpointInfo[]>([]);
  const [samples, setSamples] = useState<SampleImageItem[]>([]);
  const [primaryId, setPrimaryId] = useState<string>("");
  const [compareId, setCompareId] = useState<string>("");
  const [oodThreshold, setOodThreshold] = useState<number>(0.45);
  const [sceneMode, setSceneMode] = useState<boolean>(false);

  const [previewUrl, setPreviewUrl] = useState<string>("");
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<string>("");

  const [primaryResult, setPrimaryResult] = useState<SinglePredictionResult | null>(null);
  const [compareResult, setCompareResult] = useState<SinglePredictionResult | null>(null);
  const [sceneResults, setSceneResults] = useState<CropResult[]>([]);

  const [cameraOpen, setCameraOpen] = useState<boolean>(false);
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);

  useEffect(() => {
    let loadedPrimary = "";
    let loadedCompare = "";

    const init = async () => {
      try {
        const list = await apiFetch<CheckpointInfo[]>("/runs/checkpoints/all");
        setCheckpoints(list);
        const active = list.find((c) => c.is_active) || list[0];
        if (active) {
          loadedPrimary = String(active.id);
          setPrimaryId(loadedPrimary);
        }
        const seqFt = list.find((c) => c.method === "seq_ft" && c.stage_idx === active?.stage_idx);
        if (seqFt) {
          loadedCompare = String(seqFt.id);
          setCompareId(loadedCompare);
        }
      } catch {
        // ignore offline
      }

      try {
        const sampleList = await apiFetch<SampleImageItem[]>("/predict/samples");
        setSamples(sampleList);
        const params = new URLSearchParams(window.location.search);
        const targetSample = params.get("sample");
        if (targetSample) {
          const match = sampleList.find((s) => s.filename === targetSample) || sampleList[0];
          if (match) {
            const origin = API_BASE.replace(/\/api$/, "");
            const resp = await fetch(`${origin}${match.url}`);
            const blob = await resp.blob();
            const file = new File([blob], match.filename, { type: blob.type || "image/jpeg" });
            setSelectedFile(file);
            setPreviewUrl(URL.createObjectURL(file));
            if (params.get("auto") === "1") {
              setLoading(true);
              const form = new FormData();
              form.append("file", file);
              if (loadedPrimary) form.append("checkpoint_id", loadedPrimary);
              if (loadedCompare) form.append("compare_checkpoint_id", loadedCompare);
              form.append("ood_threshold", "0.45");
              const res = await apiFetch<{
                primary: SinglePredictionResult;
                comparison: SinglePredictionResult | null;
              }>("/predict", { method: "POST", body: form });
              setPrimaryResult(res.primary);
              setCompareResult(res.comparison);
              setLoading(false);
            }
          }
        }
      } catch {
        setLoading(false);
      }
    };

    init();

    return () => {
      streamRef.current?.getTracks().forEach((t) => t.stop());
    };
  }, []);

  const loadSampleFromUrl = async (sample: SampleImageItem) => {
    setError("");
    const origin = API_BASE.replace(/\/api$/, "");
    const resp = await fetch(`${origin}${sample.url}`);
    const blob = await resp.blob();
    const file = new File([blob], sample.filename, { type: blob.type || "image/jpeg" });
    handleFilePick(file);
  };

  const handleFilePick = (file: File | null) => {
    if (!file) return;
    setSelectedFile(file);
    setPreviewUrl(URL.createObjectURL(file));
    setPrimaryResult(null);
    setCompareResult(null);
    setSceneResults([]);
    setError("");
  };

  const toggleCamera = async () => {
    if (cameraOpen) {
      streamRef.current?.getTracks().forEach((t) => t.stop());
      setCameraOpen(false);
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "environment" } });
      streamRef.current = stream;
      setCameraOpen(true);
      setTimeout(() => {
        if (videoRef.current) videoRef.current.srcObject = stream;
      }, 100);
    } catch {
      setError("Webcam access unavailable or denied.");
    }
  };

  const captureFrame = () => {
    if (!videoRef.current) return;
    const canvas = document.createElement("canvas");
    canvas.width = videoRef.current.videoWidth || 640;
    canvas.height = videoRef.current.videoHeight || 480;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.drawImage(videoRef.current, 0, 0, canvas.width, canvas.height);
    canvas.toBlob((blob) => {
      if (!blob) return;
      const file = new File([blob], "webcam_capture.jpg", { type: "image/jpeg" });
      handleFilePick(file);
      toggleCamera();
    }, "image/jpeg");
  };

  const runInference = async () => {
    if (!selectedFile) {
      setError("Select or capture a product image first.");
      return;
    }
    setLoading(true);
    setError("");
    try {
      const form = new FormData();
      form.append("file", selectedFile);
      if (primaryId) form.append("checkpoint_id", primaryId);
      form.append("ood_threshold", String(oodThreshold));

      if (sceneMode) {
        const res = await apiFetch<{ num_crops: number; results: CropResult[] }>("/predict/scene-crops", {
          method: "POST",
          body: form,
        });
        setSceneResults(res.results);
        setPrimaryResult(null);
        setCompareResult(null);
      } else {
        if (compareId) form.append("compare_checkpoint_id", compareId);
        const res = await apiFetch<{
          primary: SinglePredictionResult;
          comparison: SinglePredictionResult | null;
        }>("/predict", { method: "POST", body: form });
        setPrimaryResult(res.primary);
        setCompareResult(res.comparison);
        setSceneResults([]);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Prediction failed");
    } finally {
      setLoading(false);
    }
  };

  const renderPredCard = (title: string, res: SinglePredictionResult) => (
    <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-5 space-y-4">
      <div className="flex items-center justify-between">
        <div>
          <span className="text-xs font-semibold uppercase tracking-wider text-slate-400">
            {title}
          </span>
          <h3 className="text-lg font-bold text-white">
            {res.method} • Stage {res.stage_idx} ({res.num_classes} SKUs)
          </h3>
        </div>
        <span className="rounded-full bg-slate-800 px-2.5 py-1 font-mono text-xs text-emerald-300">
          {res.inference_ms.toFixed(1)} ms ({res.device})
        </span>
      </div>

      {res.is_ood_rejected ? (
        <div className="flex items-center gap-3 rounded-lg border border-amber-500/40 bg-amber-500/10 p-3 text-sm text-amber-200">
          <AlertTriangle className="h-5 w-5 shrink-0 text-amber-400" />
          <div>
            <div className="font-semibold">Out-of-Catalogue Product Rejected</div>
            <div className="text-xs">
              Confidence {(res.confidence * 100).toFixed(1)}% is below threshold{" "}
              {(res.ood_threshold * 100).toFixed(0)}% (best raw guess: {res.raw_top1_label}).
            </div>
          </div>
        </div>
      ) : (
        <div className="flex items-center gap-3 rounded-lg border border-emerald-500/30 bg-emerald-500/10 p-3">
          <CheckCircle2 className="h-5 w-5 shrink-0 text-emerald-400" />
          <div className="flex-1">
            <div className="flex items-center gap-2">
              <span className="text-base font-bold text-white">{res.top1_label}</span>
              {res.is_retired_sku && (
                <span className="rounded bg-rose-500/20 px-2 py-0.5 text-[11px] font-semibold text-rose-300">
                  RETIRED SKU
                </span>
              )}
            </div>
            <div className="text-xs text-slate-300">
              Confidence: {(res.confidence * 100).toFixed(2)}% • Normalized Entropy:{" "}
              {res.normalized_entropy.toFixed(3)}
            </div>
          </div>
        </div>
      )}

      <div className="space-y-2">
        <div className="text-xs font-medium text-slate-400">TOP-K PREDICTIONS & STAGE PROVENANCE</div>
        {res.predictions.map((p) => (
          <div key={p.class_idx} className="space-y-1">
            <div className="flex items-center justify-between text-xs">
              <div className="flex items-center gap-2">
                <span className="font-medium text-slate-200">{p.label}</span>
                <span className="rounded bg-slate-800 px-1.5 py-0.5 text-[10px] text-sky-300">
                  Stage {p.stage_introduced}
                </span>
                {p.status === "retired" && (
                  <span className="rounded bg-rose-500/20 px-1.5 py-0.5 text-[10px] text-rose-300">
                    retired
                  </span>
                )}
              </div>
              <span className="font-mono text-slate-300">{(p.confidence * 100).toFixed(2)}%</span>
            </div>
            <div className="h-2 w-full overflow-hidden rounded-full bg-slate-800">
              <div
                className="h-full rounded-full bg-emerald-500 transition-all"
                style={{ width: `${Math.max(2, p.confidence * 100)}%` }}
              />
            </div>
          </div>
        ))}
      </div>
    </div>
  );

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-white">Live SKU Recognition & Comparison</h1>
        <p className="text-sm text-slate-400">
          Classify isolated grocery products or shelf crops, enforce out-of-catalogue rejection, and
          compare EWC against sequential fine-tuning on identical test inputs.
        </p>
      </div>

      <div className="grid gap-6 lg:grid-cols-12">
        {/* Left Controls */}
        <div className="space-y-4 lg:col-span-5">
          <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-5 space-y-4">
            <div className="flex gap-2">
              <label className="flex flex-1 cursor-pointer items-center justify-center gap-2 rounded-lg border border-dashed border-slate-600 bg-slate-950/60 px-4 py-3 text-sm font-medium text-slate-200 hover:border-emerald-500">
                <Upload className="h-4 w-4 text-emerald-400" />
                Upload Image
                <input
                  type="file"
                  accept="image/*"
                  className="hidden"
                  onChange={(e) => handleFilePick(e.target.files?.[0] || null)}
                />
              </label>
              <button
                type="button"
                onClick={toggleCamera}
                className="inline-flex items-center gap-2 rounded-lg border border-slate-700 bg-slate-800 px-4 py-3 text-sm font-medium text-slate-200 hover:bg-slate-700"
              >
                <Camera className="h-4 w-4 text-sky-400" />
                {cameraOpen ? "Close" : "Webcam"}
              </button>
            </div>

            {cameraOpen && (
              <div className="space-y-2">
                <video ref={videoRef} autoPlay playsInline className="w-full rounded-lg bg-black" />
                <button
                  type="button"
                  onClick={captureFrame}
                  className="w-full rounded-lg bg-sky-500 py-2 text-sm font-semibold text-slate-950 hover:bg-sky-400"
                >
                  Capture Product Photo
                </button>
              </div>
            )}

            {previewUrl && (
              <div className="overflow-hidden rounded-lg border border-slate-800 bg-slate-950 p-2">
                <img
                  src={previewUrl}
                  alt="Preview"
                  className="mx-auto max-h-60 rounded object-contain"
                />
              </div>
            )}

            {samples.length > 0 && (
              <div className="space-y-1.5">
                <span className="block text-[11px] font-medium uppercase tracking-wider text-slate-400">
                  Quick Test Samples (Stages 1–5)
                </span>
                <div className="flex flex-wrap gap-1.5">
                  {samples.map((s) => (
                    <button
                      key={s.filename}
                      type="button"
                      onClick={() => loadSampleFromUrl(s)}
                      className="rounded-md border border-slate-700 bg-slate-950 px-2 py-1 text-[11px] text-slate-300 transition hover:border-emerald-500 hover:text-emerald-300"
                    >
                      {s.filename.replace(/\.jpg$/i, "")}
                    </button>
                  ))}
                </div>
              </div>
            )}

            <div className="space-y-3 pt-1 text-sm">
              <div>
                <label className="block text-xs font-medium text-slate-400 mb-1">
                  Primary Checkpoint (EWC / Active)
                </label>
                <select
                  value={primaryId}
                  onChange={(e) => setPrimaryId(e.target.value)}
                  className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-slate-200"
                >
                  {checkpoints.map((c) => (
                    <option key={c.id} value={c.id}>
                      #{c.id} — {c.run_name} (Stage {c.stage_idx}, {c.num_classes} SKUs,{" "}
                      {(c.acc_overall * 100).toFixed(1)}%)
                    </option>
                  ))}
                </select>
              </div>

              {!sceneMode && (
                <div>
                  <label className="block text-xs font-medium text-slate-400 mb-1">
                    Side-by-Side Comparison Checkpoint (Optional Baseline)
                  </label>
                  <select
                    value={compareId}
                    onChange={(e) => setCompareId(e.target.value)}
                    className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-slate-200"
                  >
                    <option value="">None (Single Model)</option>
                    {checkpoints.map((c) => (
                      <option key={c.id} value={c.id}>
                        #{c.id} — {c.run_name} (Stage {c.stage_idx}, {c.method})
                      </option>
                    ))}
                  </select>
                </div>
              )}

              <div>
                <div className="flex justify-between text-xs text-slate-400 mb-1">
                  <span>OOD Rejection Confidence Threshold</span>
                  <span className="font-mono text-emerald-300">{(oodThreshold * 100).toFixed(0)}%</span>
                </div>
                <input
                  type="range"
                  min={0.1}
                  max={0.9}
                  step={0.05}
                  value={oodThreshold}
                  onChange={(e) => setOodThreshold(Number(e.target.value))}
                  className="w-full accent-emerald-500"
                />
              </div>

              <label className="flex items-center gap-2 text-xs text-slate-300 cursor-pointer">
                <input
                  type="checkbox"
                  checked={sceneMode}
                  onChange={(e) => setSceneMode(e.target.checked)}
                  className="rounded accent-emerald-500"
                />
                <Grid className="h-3.5 w-3.5 text-sky-400" />
                Enable Decoupled Multi-Crop Shelf Proposal Mode
              </label>

              <button
                type="button"
                onClick={runInference}
                disabled={loading}
                className="flex w-full items-center justify-center gap-2 rounded-xl bg-emerald-500 py-2.5 text-sm font-semibold text-slate-950 hover:bg-emerald-400 disabled:opacity-50"
              >
                <ScanLine className="h-4 w-4" />
                {loading ? "Classifying..." : "Recognize Product"}
              </button>

              {error && <p className="text-xs text-rose-400">{error}</p>}
            </div>
          </div>
        </div>

        {/* Right Predictions */}
        <div className="space-y-4 lg:col-span-7">
          {primaryResult && renderPredCard("Primary Checkpoint", primaryResult)}
          {compareResult && renderPredCard("Comparison Baseline", compareResult)}

          {sceneResults.length > 0 && (
            <div className="space-y-3">
              <h3 className="text-sm font-semibold text-slate-300">
                Decoupled Shelf Crop Proposals ({sceneResults.length} regions)
              </h3>
              <div className="grid gap-3 sm:grid-cols-2">
                {sceneResults.map((item) => (
                  <div
                    key={item.crop.crop_idx}
                    className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 text-sm"
                  >
                    <div className="flex justify-between text-xs text-slate-400 mb-1">
                      <span>{item.crop.source}</span>
                      <span>{item.prediction.inference_ms.toFixed(1)} ms</span>
                    </div>
                    <div className="font-bold text-white">{item.prediction.top1_label}</div>
                    <div className="text-xs text-emerald-300">
                      Conf: {(item.prediction.confidence * 100).toFixed(1)}%
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}

          {!primaryResult && sceneResults.length === 0 && (
            <div className="flex h-64 items-center justify-center rounded-xl border border-dashed border-slate-800 bg-slate-900/30 text-sm text-slate-500">
              Upload a grocery SKU image and click &quot;Recognize Product&quot; to inspect predictions.
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
