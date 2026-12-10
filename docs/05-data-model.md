# 05 — Data Model

These docs describe the open-source extensions built on Meta's [Universal Brain Model](https://aidemos.atmeta.com/universal-brain/blog/) — the foundation model for EEG, MEG, iEEG, fMRI and fNIRS announced with the 74-task NeuralBench benchmark.

Types are defined once in `packages/desktop/src/types/index.ts` and
mirrored by the Rust/Python payloads — keep them in sync manually.

## Core

- **Project** — `id, name, root_path, created_at, modified_at,
description?`. Root folder holds `recordings/` and outputs.
- **WorkerHealth** — `status` (`starting|ready|degraded|stopped|error`),
  `python_version`, `packages` map, `detail`.
- **SystemStats / GpuInfo** — CPU %, memory/disk used+total, GPU list,
  uptime; produced by `system::collect()` in Rust.
- **Job / JobState** — `queued → initialising → running →
cancelling → completed|failed|cancelled`, with `progress` 0..1,
  `detail`, timestamps, `error`.
- **EngineEvent** — `{job_id?, type, data}` stream from the worker.

## Datasets (phase 2)

- **RecordingEntry** — catalog row: `path, name, size_bytes, format,
relative?, imported_from?`.
- **RecordingInfo** — `inspect` result: `sfreq, n_times, duration_s,
n_channels, channel_names, channel_types, bads, meas_date,
highpass, lowpass, size_bytes`.
- **PreviewMeta** — `preview` result: `npy_path, shape, sfreq,
original_sfreq, decimation, t_start, duration_s, channel_names, bads,
units`. Previews are decimated `.npy` files rendered via
  `services/npy.ts`; raw binary reads go through the
  `read_binary_file` command (`.npy` only).

## Models

- **ModelDevice** — recording modality: `eeg | meg | ieeg | fnirs | fmri`.
- **ModelInfo / ModelCatalogue** — `models.catalogue` result: per-model
  id, family, architecture, parameter/token dims, modalities, licence,
  HF repo, availability.
- **ModelDownloadState** — per-checkpoint download status from
  `models.status`.
- **InferenceResult** — `models.inference` result: windows, token/pool
  shapes, dtype, compute device, output `.npy` paths.

## Analytics / brain

- **EmbeddingFile** — `embeddings.list` row: path, shape, size.
- **PcaResult** — `analytics.pca` result: coords, explained variance.
- **SensorData / SensorChannel** — `brain.sensors` result: channel
  positions, kinds, coil types, bad flags, coordinate frame, unit.

## Experiments / benchmarks / reports

- **ExperimentRecord** — `experiments.run`/`list` row: split strategy,
  model, metrics, CV scores, warnings, software versions.
- **BenchmarkInfo / BenchmarkRun** — `benchmarks.*` payloads: devices,
  tasks, models, suites, CUDA availability, run records.
- **ReportFile** — `reports.list` row: path, name, size.
