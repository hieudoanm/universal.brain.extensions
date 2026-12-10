import type {
  BenchmarkInfo,
  BenchmarkRun,
  EmbeddingFile,
  ExperimentRecord,
  InferenceResult,
  PreviewMeta,
  Project,
  RecordingEntry,
  RecordingInfo,
  SensorData,
  SurfaceData,
  SystemStats,
  WorkerHealth,
} from '../types';

export const project = (id = 'p1'): Project => ({
  id,
  name: `project ${id}`,
  root_path: `/tmp/${id}`,
  created_at: '2026-01-01',
  modified_at: '2026-01-01',
  description: null,
});

export const recording = (path = '/tmp/p1/rec/a_raw.fif'): RecordingEntry => ({
  path,
  name: path.split('/').pop() ?? path,
  size_bytes: 2048,
  format: 'fif',
});

export const recordingInfo = (
  over: Partial<RecordingInfo> = {}
): RecordingInfo => ({
  path: '/tmp/p1/rec/a_raw.fif',
  name: 'a_raw.fif',
  format: 'fif',
  kind: 'timeseries',
  sfreq: 1000,
  n_times: 1000,
  duration_s: 1,
  n_channels: 3,
  channel_names: ['Fp1', 'Fp2', 'bad1'],
  channel_types: { eeg: 3 },
  bads: ['bad1'],
  meas_date: '',
  description: '',
  highpass: 0.1,
  lowpass: 100,
  size_bytes: 2048,
  ...over,
});

export const previewMeta = (over: Partial<PreviewMeta> = {}): PreviewMeta => ({
  npy_path: '/tmp/p1/preview.npy',
  shape: [2, 100],
  sfreq: 1000,
  original_sfreq: 1000,
  decimation: 1,
  t_start: 0,
  duration_s: 0.1,
  channel_names: ['Fp1', 'Fp2'],
  bads: [],
  units: 'V',
  ...over,
});

export const embedding = (path = '/tmp/p1/e.npy'): EmbeddingFile => ({
  path,
  name: path.split('/').pop() ?? path,
  shape: [10, 64],
  size_bytes: 2560,
  tokens_path: null,
});

export const experimentRecord = (
  over: Partial<ExperimentRecord> = {}
): ExperimentRecord => ({
  id: 'exp-1',
  created_at: '2026-01-02T00:00:00Z',
  embedding_path: '/e.npy',
  recording: null,
  label_source: 'events',
  n_windows: 10,
  n_dropped: 1,
  n_labels: 2,
  label_names: ['a', 'b'],
  is_classification: true,
  model: 'logistic_regression',
  split: 'block',
  test_size: 0.25,
  seed: 0,
  train_size: 7,
  test_size_actual: 2,
  metrics: { accuracy: 0.9 },
  cv: { folds: 3, scores: [0.8, 0.9, 1.0], mean: 0.9 },
  warnings: ['small test set'],
  versions: { sklearn: '1.5', numpy: '2.1' },
  record_path: '/tmp/p1/reports/exp-1.json',
  ...over,
});

export const inferenceResult = (
  over: Partial<InferenceResult> = {}
): InferenceResult => ({
  recording: 'a_raw.fif',
  model_size: 'tiny',
  device: 'meg',
  windows: 4,
  starts_s: [0, 8, 16, 24],
  window_duration_s: 8,
  tokens_shape: [4, 16, 64],
  token_dim: 64,
  pooled_shape: [4, 64],
  dtype: 'float32',
  compute_device: 'cpu',
  torch_version: '2.4',
  tokens_path: '/tmp/tokens.npy',
  pooled_path: '/tmp/pooled.npy',
  ...over,
});

export const benchmarkInfo = (
  over: Partial<BenchmarkInfo> = {}
): BenchmarkInfo => ({
  devices: ['eeg', 'meg'],
  all_devices: ['eeg', 'meg', 'ieeg', 'fmri', 'fnirs'],
  tasks: ['age', 'memory', 'disorder'],
  models: ['universal-brain'],
  suites: ['lite'],
  benchmark_versions: { neuralbench: '1.0' },
  fm_models: [],
  hardware: { cuda_available: false, cuda_device_count: 0, cuda_names: [] },
  note: 'NeuralBench note',
  ...over,
});

export const benchmarkRun = (
  over: Partial<BenchmarkRun> = {}
): BenchmarkRun => ({
  id: 'br-1',
  created_at: '2026-01-02T00:00:00Z',
  kind: 'neuralbench',
  device: 'eeg',
  tasks: ['age'],
  models: null,
  datasets: null,
  debug: true,
  n_results: 3,
  results: [],
  ...over,
});

export const sensorData = (over: Partial<SensorData> = {}): SensorData => ({
  path: '/tmp/p1/rec/a_raw.fif',
  coordinate_frame: 'head',
  unit: 'm',
  n_channels: 3,
  n_with_position: 2,
  channels: [
    {
      name: 'MEG0111',
      kind: 1,
      coil_type: 0,
      position: [0.1, 0.0, 0.05],
      bad: false,
    },
    {
      name: 'EEG001',
      kind: 2,
      coil_type: 0,
      position: [0.0, 0.1, 0.1],
      bad: true,
    },
    { name: 'STI014', kind: 3, coil_type: 0, position: null, bad: false },
  ],
  ...over,
});

export const surfaceData = (): SurfaceData => ({
  mesh: 'fsaverage5',
  coordinate_frame: 'head',
  unit: 'm',
  surfaces: {
    infl_left: {
      vertices: [
        [0, 0, 0],
        [0.1, 0, 0],
        [0, 0.1, 0],
      ],
      faces: [[0, 1, 2]],
    },
    infl_right: {
      vertices: [
        [0, 0, 0.05],
        [0.1, 0, 0.05],
        [0, 0.1, 0.05],
      ],
      faces: [[0, 1, 2]],
    },
    pial_left: {
      vertices: [
        [0, 0, 0.01],
        [0.1, 0, 0.01],
        [0, 0.1, 0.01],
      ],
      faces: [[0, 1, 2]],
    },
  },
});

export const health = (over: Partial<WorkerHealth> = {}): WorkerHealth => ({
  status: 'ready',
  python_version: '3.13.0',
  packages: { numpy: '2.1.0', mne: '1.8.0' },
  detail: null,
  ...over,
});

export const stats = (over: Partial<SystemStats> = {}): SystemStats => ({
  cpu_percent: 12.4,
  memory_used_bytes: 1024 ** 3,
  memory_total_bytes: 4 * 1024 ** 3,
  gpu: [
    {
      name: 'RTX 4090',
      vendor: 'nvidia',
      memory_total_bytes: null,
      memory_used_bytes: null,
      utilization_percent: 42,
    },
  ],
  disk_used_bytes: 500 * 1024 ** 2,
  disk_total_bytes: 2 * 1024 ** 3,
  uptime_seconds: 3661,
  ...over,
});
