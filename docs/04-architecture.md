# 04 — Architecture

Per-package diagrams live in `assets/diagrams/png/` — engine
(`01-engine`), pipeline (`02-pipeline`), adapters (`03`–`05`) and Studio
(`06-studio`).

## Layers

```
React UI (zustand stores, services/backend.ts)
        │  invoke() / listen("engine-event")
Tauri commands (src-tauri/src/commands, filesystem, system)
        │  WorkerManager spawns + supervises
Python worker (packages/engine, universal_brain_engine.worker)
        │  newline-delimited JSON over stdin/stdout
universal_brain_engine.* modules → MNE / UB / sklearn …
```

| Layer                        | Responsibility                                                                                                                             |
| ---------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------ |
| `packages/desktop/src`       | UI, Zustand stores, typed `invoke` wrappers only                                                                                           |
| `packages/desktop/src-tauri` | worker lifecycle, project index, system stats, dialogs, IPC                                                                                |
| `packages/engine`            | all scientific work: MNE/NIfTI/CIFTI I/O, UB processor/encoder, sklearn, neuralbench, reports                                              |
| `packages/pipeline`          | headless orchestration: `Dataset`/`Pipeline` SDK + `ubflow` CLI calling engine functions in-process                                        |
| `packages/contract`          | shared neural-data types (`StreamChunk`/`Event`) + `RingBuffer`; numpy-only, depended on by engine and adapters                            |
| `packages/adapters`          | live EEG acquisition (LSL/OpenBCI/BrainFlow) → `(channels, samples)` ring buffers; separate `uv` projects, not part of the worker protocol |
| `packages/landing`           | static site: downloads, `/docs` (renders `md/docs/`), `/blog` (renders `md/blog/`)                                                         |

Rust never does neuroscience; Python never touches the UI.

## Scientific stack (verified against upstream)

- **Universal Brain** (`facebookresearch/universal-brain`): Meta's open foundation model for brain activity — one encoder for EEG, MEG, iEEG, ECoG, fMRI (CIFTI) and fNIRS, trained on 113k hours across 526 studies and first on every device of NeuralBench ([announcement](https://aidemos.atmeta.com/universal-brain/blog/)). Use `load_processor()` / `load_encoder()` for XTiny/Tiny/Small/Base checkpoints on Hugging Face (`facebook/universal-brain-*`). Large has no released checkpoint.
- **NeuroAI** (`facebookresearch/neuroai`): NeuralFetch (dataset download), NeuralSet (data model), NeuralTrain, NeuralBench (foundation-model benchmarks need CUDA — CPU only for debug paths), NeuralReport.
- Processing must go through the official processor/encoder APIs; the app never reimplements preprocessing.

## Transport: stdio JSONL, not HTTP

Requests are `{"id", "method", "params"}`; responses correlate by `id`; async work emits event lines that Rust re-emits as the `engine-event` Tauri channel (`{job_id?, type, data}`).

A pipe is private to the parent process — no port, no auth token, no origin checks. Satisfies the IPC requirements with less machinery.

**Large data never crosses as JSON.** Recordings, embeddings and previews are written by the engine as `.npy`/chunked binary files; the frontend reads them via the `read_binary_file` command (`.npy` only) or memory-mapped reads in later phases.

## Boundaries

- **Frontend** owns presentation and UI state only; durable state lives in Rust (`ProjectStore`) or on disk (project root, `recordings/index.json`).
- **Rust core** owns process supervision, filesystem policy (path filtering, `.npy`-only binary reads) and system stats. It never does scientific work.
- **Python engine** owns all domain logic. Launched as `uv run --project packages/engine python -m universal_brain_engine.worker` in dev; packaged builds ship the engine as a Tauri resource and fall back to `PYTHONPATH=src` + system python when `uv` is absent.
- Handlers are registered in `worker.METHODS` — adding a method requires a frontend type in `src/types/index.ts` and a store action.

## State

Zustand stores per domain (`application`, `project`, `job`, `settings`, …). Only lightweight UI state is persisted (zustand `persist` for settings); projects are indexed in `projects.json` under the OS app-data dir, with project payloads in the user-chosen folder.

## Failure model

Worker crash → `worker.exited` event → health `error`; UI offers restart. Engine errors return as JSON-RPC errors, surfaced in the job store as `failed` jobs.

## Status

All planned phases are implemented: app shell + worker lifecycle (phase 1), `datasets.*` import/inspect/preview (phase 2), Model Laboratory `models.*` catalogue/download/inference (phase 3), Visual Analytics + Brain Explorer `embeddings.*`/`analytics.*`/`brain.*` (phase 4), Experiment Studio `experiments.*` with leakage-safe splits (phase 5), NeuralBench `benchmarks.*` + `reports.*` export (phase 6), and the distributable app bundle (phase 7).
