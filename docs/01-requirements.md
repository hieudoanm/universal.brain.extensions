# 01 — Requirements

## Functional

- **FR-1** The app must launch a native window with a sidebar workspace navigator, a status bar and a command palette.
- **FR-2** Users must be able to create and open projects; each project has a `root_path` on disk.
- **FR-3** The app must spawn and supervise a Python engine worker, reporting `starting → ready → degraded/stopped/error` health.
- **FR-4** Users must be able to import neuroscience recordings (`.fif .edf .bdf .vhdr .vmrk .set .snirf`) into a project and inspect them (format, sfreq, channels, duration, bads).
- **FR-5** The engine must stream job events (`job_id`, `type`, `data`) so the UI can render progress for long-running work.
- **FR-6** The status bar must show live system stats (CPU, memory, GPU, disk, uptime) collected by the Rust core.

## Pipeline (`packages/pipeline`)

- **FR-7** The SDK must expose `Dataset` (inspect/validate/SHA-256) and `Pipeline` (ordered named stages) that run headless without the desktop app.
- **FR-8** Every run must write a self-describing `experiment.json` record (dataset checksum, stage params/outputs, software versions) on success and failure; records must be reloadable (`load_record`) and diffable (`compare`).
- **FR-9** Custom stages must be registrable (`register_stage`) without forking the package.
- **FR-10** The `ubflow` CLI must cover dataset inspect/validate/fetch, preprocess, analysis (pca/umap/tsne/cluster), experiment run/list/show/compare, export and YAML-driven pipeline runs.

## Contract (`packages/contract`)

- **FR-17** `universal-brain-contract` must provide the shared neural-data types — `StreamChunk` (data + timestamps + channel metadata + events + provenance), `Event`, and `RingBuffer` — numpy-only, depended on by engine and adapters, with no I/O or heavy dependencies.

## Adapters (`packages/adapters`)

- **FR-11** Each adapter must expose the same `Source` interface: `start()`/`stop()` (context-manager), `read(n, timeout)` → newest `(channels, samples)` float32 window or `None`, `read_chunk(n, timeout)` → `StreamChunk | None`, and `sfreq` / `n_channels` / `channel_names` / `dropped_samples`.
- **FR-12** Adapters must buffer ~30 s of data via the shared `RingBuffer`, drop oldest samples on overflow with a `dropped` counter, and keep vendor SDKs fakeable so tests need no hardware.
- **FR-13** `universal-brain-adapter-openbci` must map board names to BrainFlow ids and ship the `ubci-list` CLI.

## Landing (`packages/landing`)

- **FR-14** The site must statically export (`output: "export"`) under `basePath /universal.brain.extensions` — no server features.
- **FR-15** `/docs` must render `md/docs/` with sidebar grouping, TOC, prev/next and search; `/blog` must render `md/blog/` posts.
- **FR-16** `/downloads` must link the current release assets (`ubx-<os>-<arch>.*`) and document building from source.

## Non-functional

- **NFR-1** The Python worker must never block the UI thread; all engine calls are async over stdio JSON-RPC.
- **NFR-2** Engine startup must tolerate a cold `uv` environment (first-run resolution allowed up to 120 s).
- **NFR-3** File access commands must be restricted — e.g. binary reads are limited to `.npy` files.
- **NFR-4** All commits must pass `scripts/check.sh` (fmt, clippy, ruff, pytest, frontend build) — including ≥80% coverage gates on the engine, pipeline and adapters.
- **NFR-5** Engine/pipeline/adapters are `uv` projects; JS is pnpm + Turborepo; no conda, no Electron.
