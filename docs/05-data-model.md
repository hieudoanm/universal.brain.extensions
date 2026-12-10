# 05 — Data Model

These docs describe the open-source extensions built on Meta's [Universal Brain Model](https://aidemos.atmeta.com/universal-brain/blog/) — the foundation model for EEG, MEG, iEEG, fMRI and fNIRS announced with the 74-task NeuralBench benchmark.

Types are defined once in `packages/desktop/src/types/index.ts` and mirrored by the Rust/Python payloads — keep them in sync manually.

## Core

- **Project** — `id, name, root_path, created_at, modified_at, description?`. Root folder holds `recordings/` and outputs.
- **WorkerHealth** — `status` (`starting|ready|degraded|stopped|error`), `python_version`, `packages` map, `detail`.
- **SystemStats / GpuInfo** — CPU %, memory/disk used+total, GPU list, uptime; produced by `system::collect()` in Rust.
- **Job / JobState** — `queued → initialising → running → cancelling → completed|failed|cancelled`, with `progress` 0..1, `detail`, timestamps, `error`.
- **EngineEvent** — `{job_id?, type, data}` stream from the worker.

## Datasets (phase 2)

- **RecordingEntry** — catalog row: `path, name, size_bytes, format, relative?, imported_from?`.
- **RecordingInfo** — `inspect` result: `sfreq, n_times, duration_s, n_channels, channel_names, channel_types, bads, meas_date, highpass, lowpass, size_bytes`.
- **PreviewMeta** — `preview` result: `npy_path, shape, sfreq, original_sfreq, decimation, t_start, duration_s, channel_names, bads, units`. Previews are decimated `.npy` files rendered via `services/npy.ts`; raw binary reads go through the `read_binary_file` command (`.npy` only).

## Models

- **ModelDevice** — recording modality: `eeg | meg | ieeg | fnirs | fmri`.
- **ModelInfo / ModelCatalogue** — `models.catalogue` result: per-model id, family, architecture, parameter/token dims, modalities, licence, HF repo, availability.
- **ModelDownloadState** — per-checkpoint download status from `models.status`.
- **InferenceResult** — `models.inference` result: windows, token/pool shapes, dtype, compute device, output `.npy` paths.

## Analytics / brain

- **EmbeddingFile** — `embeddings.list` row: path, shape, size.
- **PcaResult / UmapResult / TsneResult / ClusterResult** — `analytics.*` results: coords (+explained variance for PCA), cluster labels/inertia/silhouette; `AnalysisMethod` = `pca|umap|tsne|cluster`.
- **SensorData / SensorChannel** — `brain.sensors` result: channel positions, kinds, coil types, bad flags, coordinate frame, unit.

## Experiments / benchmarks / reports

- **ExperimentRecord** — `experiments.run`/`list` row: split strategy, model, metrics, CV scores, warnings, software versions.
- **ExperimentCompare** — `experiments.compare` result: per-metric `{a, b, delta}` between two runs.
- **BenchmarkInfo / BenchmarkRun** — `benchmarks.*` payloads: devices, tasks, models, suites, CUDA availability, run records.
- **ReportFile** — `reports.list` row: path, name, size.

## Pipeline (`packages/pipeline`)

- **Pipeline record** (`experiment.json`) — `id, created_at, status, error, duration_s, dataset {path,name,sha256,format,kind,sfreq, n_channels,duration_s}, stages [{name,params,outputs|result}], out_dir, versions {python, universal-brain-flow, universal-brain-engine, torch}`. Written on success _and_ failure; reloaded via `load_record`, diffed via `compare`.
- **Stage context** — internal dict threaded through stages: `dataset`, `data_path` (set by `preprocess`), `pooled_path` (set by `features`/`embed`), `out_dir`, `params`. Custom stages registered via `register_stage(name, fn)` receive it and return JSON-serialisable dicts.

## Contract (`packages/contract`)

- **`StreamChunk`** — one window of neural data: `data` `(channels, samples)` float32 (always), `timestamps` (seconds on the source clock, `None` = no timing), `sampling_rate` (Hz or `None`), parallel `channel_names`/`channel_types`/`units` (empty = unknown), `events` (`Event` markers), `source_id`/`subject_id`/`session_id` provenance, free-form `metadata`. `validate()` returns problems; missing metadata is preserved, never fabricated.
- **`Event`** — point/interval marker: `onset`, `duration` (0 = point), `label`, on the chunk's time base.
- **`RingBuffer`** — bounded thread-safe FIFO of chunks shared by all adapters; eviction order time-based (`max_seconds`) → sample-cap (`max_samples`) → chunk-count (`max_chunks`); `newest(n)` is non-consuming; `dropped` counts overflow.

## Adapters (`packages/adapters`)

- **Source contract** — `start()`/`stop()`/`__enter__`/`__exit__`, `read(n_samples=None, timeout=1.0)` → newest `(channels, n)` float32 window or `None`, `read_chunk(n_samples=None, timeout=1.0)` → `StreamChunk | None`, properties `sfreq`, `n_channels`, `channel_names`, `dropped_samples`. Implementations: `LslSource` (pylsl), `BrainflowSource` (BoardShim), `OpenBCISource` (BrainFlow presets + `BOARDS` name map).
- Buffering is the shared `RingBuffer` from `universal-brain-contract` (~30 s default); overflow drops oldest samples, counted in `dropped_samples`/`RingBuffer.dropped`.
