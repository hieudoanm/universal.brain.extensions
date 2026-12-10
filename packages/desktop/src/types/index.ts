// Shared types mirrored from the Rust/Python backend contracts.

export type WorkspaceId =
  | 'overview'
  | 'data'
  | 'brain'
  | 'models'
  | 'experiments'
  | 'analytics'
  | 'reports';

export interface Project {
  id: string;
  name: string;
  root_path: string;
  created_at: string;
  modified_at: string;
  description: string | null;
}

export interface AcceleratorInfo {
  torch?: string;
  cuda?: boolean;
  cuda_devices?: string[];
  mps?: boolean;
}

export interface WorkerHealth {
  status: 'starting' | 'ready' | 'degraded' | 'stopped' | 'error';
  python_version: string | null;
  packages: Record<string, string | null>;
  detail: string | null;
  accelerator?: AcceleratorInfo | null;
}

export interface SystemStats {
  cpu_percent: number;
  memory_used_bytes: number;
  memory_total_bytes: number;
  gpu: GpuInfo[];
  disk_used_bytes: number;
  disk_total_bytes: number;
  uptime_seconds: number;
}

export interface GpuInfo {
  name: string;
  vendor: string;
  memory_total_bytes: number | null;
  memory_used_bytes: number | null;
  utilization_percent: number | null;
}

export type JobState =
  | 'queued'
  | 'initialising'
  | 'running'
  | 'cancelling'
  | 'completed'
  | 'failed'
  | 'cancelled';

export interface Job {
  id: string;
  kind: string;
  label: string;
  state: JobState;
  progress: number | null; // 0..1
  detail: string | null;
  started_at: string | null;
  finished_at: string | null;
  error: string | null;
}

export interface EngineEvent {
  job_id?: string;
  type: string;
  data: unknown;
}

// ---- Phase 2: datasets ----

export interface RecordingEntry {
  path: string;
  name: string;
  size_bytes: number;
  format: string;
  relative?: string;
  imported_from?: string;
}

export interface ValidationReport {
  path: string;
  valid: boolean;
  errors: string[];
  warnings: string[];
  info: {
    format?: string;
    kind?: string;
    sfreq?: number | null;
    n_channels?: number;
    duration_s?: number;
    size_bytes?: number;
  } | null;
}

export interface RecordingInfo {
  path: string;
  name: string;
  format: string;
  /** "timeseries" (MNE), "nifti", "cifti-timeseries" or "cifti-scalar". */
  kind?: string;
  sfreq: number | null;
  n_times: number;
  duration_s: number;
  n_channels: number;
  channel_names: string[];
  channel_types: Record<string, number>;
  bads: string[];
  meas_date: string;
  description: string;
  highpass: number;
  lowpass: number;
  size_bytes: number;
  shape?: number[];
}

export interface PreviewMeta {
  npy_path: string;
  shape: [number, number];
  sfreq: number;
  original_sfreq: number;
  decimation: number;
  t_start: number;
  duration_s: number;
  channel_names: string[];
  bads: string[];
  units: string;
}

// ---- Phase 3: models ----

export type ModelDevice = 'eeg' | 'meg' | 'ieeg' | 'fnirs' | 'fmri';

export interface ModelInfo {
  id: string;
  name: string;
  family: string;
  version: string | null;
  architecture: string;
  parameters_m: number;
  token_dim: number;
  modalities: ModelDevice[];
  license: string;
  hf_repo: string | null;
  docs_url: string;
  available: boolean;
  unavailable_reason?: string;
}

export interface ModelCatalogue {
  models: ModelInfo[];
  devices: ModelDevice[];
  license_note: string;
}

export interface ModelDownloadState {
  repo: string;
  downloaded: boolean;
  size_bytes: number;
}

export interface InferenceResult {
  recording: string;
  model_size: string;
  device: string;
  windows: number;
  starts_s: number[];
  window_duration_s: number;
  tokens_shape: number[];
  token_dim: number;
  pooled_shape: number[];
  dtype: string;
  compute_device: string;
  torch_version: string;
  tokens_path: string;
  pooled_path: string;
}

// ---- Phase 4: visual analytics / brain explorer ----

export interface EmbeddingFile {
  path: string;
  name: string;
  shape: number[];
  size_bytes: number;
  tokens_path: string | null;
}

export interface PcaResult {
  source: string;
  input_shape: number[];
  n_components: number;
  coords: number[][];
  explained_variance_ratio: number[];
  cum_explained_variance: number;
}

export interface UmapResult {
  source: string;
  input_shape: number[];
  n_components: number;
  coords: number[][];
  n_neighbors: number;
  min_dist: number;
}

export interface TsneResult {
  source: string;
  input_shape: number[];
  n_components: number;
  coords: number[][];
  perplexity: number;
}

export interface ClusterResult {
  source: string;
  input_shape: number[];
  n_clusters: number;
  labels: number[];
  inertia: number;
  cluster_sizes: Record<string, number>;
  silhouette?: number;
}

export type AnalysisMethod = 'pca' | 'umap' | 'tsne' | 'cluster';

export interface AnalysisResult {
  method: AnalysisMethod;
  result: PcaResult | UmapResult | TsneResult | ClusterResult;
}

export interface SensorChannel {
  name: string;
  kind: number;
  coil_type: number;
  position: [number, number, number] | null;
  bad: boolean;
}

export interface SensorData {
  path: string;
  coordinate_frame: string;
  unit: string;
  n_channels: number;
  n_with_position: number;
  channels: SensorChannel[];
}

export interface SurfaceMesh {
  vertices: [number, number, number][];
  faces: [number, number, number][];
}

export interface SurfaceData {
  mesh: string;
  coordinate_frame: string;
  unit: string;
  surfaces: Record<string, SurfaceMesh>;
}

// ---- Phase 5: experiments ----

export interface ExperimentRecord {
  id: string;
  created_at: string;
  embedding_path: string;
  recording: string | null;
  label_source: string;
  synthetic?: boolean;
  task?: string;
  event_policy?: string;
  embargo_windows?: number;
  embedding?: {
    path: string;
    sha256?: string;
    model_size?: string;
    device?: string;
    windows?: number;
  };
  recording_info?: {
    path: string;
    available: boolean;
    format?: string;
    sfreq?: number;
    n_channels?: number;
    duration_s?: number;
  } | null;
  n_windows: number;
  n_dropped: number;
  n_labels: number;
  label_names: string[];
  is_classification: boolean;
  model: string;
  split: string;
  test_size: number;
  seed: number;
  train_size: number;
  test_size_actual: number;
  metrics: Record<string, number>;
  cv: {
    folds: number;
    requested_folds?: number;
    kind?: string;
    scores: number[];
    mean: number;
  } | null;
  warnings: string[];
  versions: Record<string, string>;
  record_path?: string;
}

export interface ExperimentCompare {
  a: { id: string; model: string; split: string; created_at: string };
  b: { id: string; model: string; split: string; created_at: string };
  metrics: Record<
    string,
    { a: number | null; b: number | null; delta: number | null }
  >;
}

// ---- Phase 6: NeuralBench / reports ----

export interface BenchmarkInfo {
  devices: string[];
  all_devices: string[];
  tasks: string[];
  models: string[];
  suites: string[];
  benchmark_versions: Record<string, string>;
  fm_models: string[];
  hardware: {
    cuda_available: boolean;
    cuda_device_count: number;
    cuda_names: string[];
  };
  note: string;
}

export interface BenchmarkRun {
  id: string;
  created_at: string;
  kind: string;
  device: string;
  tasks: string[];
  models: string[] | null;
  datasets: string[] | null;
  debug: boolean;
  n_results: number;
  results: unknown[];
  record_path?: string;
}

export interface ReportFile {
  path: string;
  name: string;
  size_bytes: number;
}
