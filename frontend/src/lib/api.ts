export const API_BASE =
  process.env.NEXT_PUBLIC_API_BASE || "http://127.0.0.1:8000/api";

export interface OverviewResponse {
  hardware: {
    device: string;
    cuda_available: boolean;
    gpu_name: string;
    torch_version: string;
  };
  counts: {
    datasets: number;
    skus: number;
    active_skus: number;
    completed_runs: number;
    checkpoints: number;
  };
  active_checkpoint: {
    checkpoint_id: number;
    run_name: string;
    method: string;
    stage_idx: number;
    num_classes: number;
    acc_overall: number;
    acc_old: number | null;
    acc_new: number;
    forgetting_phi: number | null;
    total_storage_bytes: number;
  } | null;
}

export interface DatasetInfo {
  id: number;
  name: string;
  version: string;
  license_name: string;
  input_format: string;
  num_classes: number;
  total_images: number;
  manifest_path: string;
}

export interface SkuItem {
  id: number;
  dataset_id: number;
  sku_code: string;
  label: string;
  class_idx: number;
  stage_introduced: number;
  sample_count: number;
  status: "active" | "retired";
}

export interface CheckpointInfo {
  id: number;
  run_id: number | null;
  run_name: string;
  method: string;
  lambda_val: number;
  stage_idx: number;
  num_classes: number;
  acc_overall: number;
  acc_old: number | null;
  acc_new: number;
  total_storage_bytes: number;
  is_active: boolean;
}

export interface StageMetric {
  stage_idx: number;
  num_seen_classes: number;
  acc_overall: number;
  acc_old: number | null;
  acc_new: number;
  forgetting_phi: number | null;
  stage_time_sec: number;
  fisher_time_sec: number;
  inference_ms_per_image: number;
  size_model_bytes: number;
  size_fisher_bytes: number;
  size_anchor_bytes: number;
  size_replay_bytes: number;
  total_storage_bytes: number;
}

export interface RunComparison {
  id: number;
  run_name: string;
  method: string;
  backbone: string;
  head_type: string;
  lambda_val: number;
  fisher_mode: string;
  fisher_samples: number;
  gamma_decay: number;
  seed: number;
  avg_incremental_acc: number | null;
  final_overall_acc: number | null;
  final_old_acc: number | null;
  final_new_acc: number | null;
  final_forgetting_phi: number | null;
  total_train_sec: number | null;
  peak_storage_bytes: number | null;
  mean_inference_ms: number | null;
  stages: StageMetric[];
}

export interface SinglePredictionResult {
  checkpoint_id: number;
  method: string;
  stage_idx: number;
  num_classes: number;
  top1_label: string;
  raw_top1_label: string;
  confidence: number;
  normalized_entropy: number;
  ood_threshold: number;
  is_ood_rejected: boolean;
  is_retired_sku: boolean;
  inference_ms: number;
  device: string;
  predictions: {
    class_idx: number;
    label: string;
    sku_code: string;
    stage_introduced: number;
    status: string;
    confidence: number;
  }[];
}

export async function apiFetch<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    ...init,
    cache: "no-store",
  });
  if (!res.ok) {
    const errText = await res.text();
    throw new Error(errText || `HTTP ${res.status}`);
  }
  return res.json() as Promise<T>;
}
