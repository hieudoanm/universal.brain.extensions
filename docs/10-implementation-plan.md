# 10 — Implementation Plan

These docs describe the open-source extensions built on Meta's [Universal Brain Model](https://aidemos.atmeta.com/universal-brain/blog/) — the foundation model for EEG, MEG, iEEG, fMRI and fNIRS announced with the 74-task NeuralBench benchmark.

All planned phases have landed; check `02-features.md` for the workspace status table. Phase numbers follow the original delivery plan.

## Phase 1 — Shell (done)

Tauri window, sidebar navigation, status bar, command palette, project store, worker supervision, system stats, `studio` theme.

## Phase 2 — Datasets (done)

Engine `datasets.*` RPC: list/import/inspect recordings (MNE formats), decimated `.npy` previews, `read_binary_file` + `pick_recording_file` commands, and the Data Explorer UI.

## Phase 3 — Models (done)

Model Laboratory: UB catalogue, checkpoint download manager, `models.inference` → `.npy` embeddings.

## Phase 4 — Visual Analytics + Brain Explorer (done)

`embeddings.list`, `analytics.pca`, `brain.sensors`, `brain.surfaces`; PCA view and 3D sensor/surface rendering.

## Phase 5 — Experiments (done)

Experiment Studio: leakage-safe splits (block/group), sklearn decoders, persisted `ExperimentRecord`s, `experiments.run`/`list`.

## Phase 6 — Benchmarks & Reports (done)

NeuralBench integration (`benchmarks.info`/`run`/`list`) and report export (`reports.export`/`list`).

## Phase 7 — Distribution (done)

Engine source bundled as a Tauri resource; `tauri build` produces `.app`/`.dmg`, `.deb`/`.AppImage`, NSIS/MSI bundles; `scripts/install-local.sh` installs from a checkout and `scripts/install.sh` fetches release artifacts. CI publishes `ubx-*` assets to a `latest` release on `master`.

## Phase 8 — Repo → extensions monorepo (done)

Rebranded `universal.brain.studio` → `universal.brain.extensions`; `ubs`/`@ubs` → `ubx`/`@ubx`; landing moved to `packages/landing` with `/docs` (renders `md/docs/`) and `/blog` (renders `md/blog/` + runnable study notebooks); `docs/` retained as the internal spec (00–13).

## Phase 9 — Pipeline extension (done)

`packages/pipeline`: `universal_brain_flow` SDK (`Dataset`, `Pipeline`, 9 built-in stages, `register_stage`) + `ubflow` CLI (dataset/preprocess/ analysis/experiment/export/pipeline). Depends on the engine as a path dependency; standalone `uv` project.

## Phase 10 — Live acquisition adapters (done)

`packages/contract` first: `universal-brain-contract` (`StreamChunk`/`Event`/`RingBuffer`, numpy-only) as the shared data contract. Then `packages/adapters/`: `universal-brain-adapter-{lsl,openbci,brainflow}` sharing the `Source` interface + `read_chunk()` → `StreamChunk`, fakeable SDKs for hardware-free tests, 80% coverage gate in `check.sh` + CI.

## Phase 11 — E2E & screenshots (done)

Playwright e2e with mocked Tauri IPC (`e2e/tauri-mock.js`, `e2e/fixtures.ts`); `screenshots.spec.ts` captures numbered workspace PNGs; `app-screenshot` CI job captures the real Tauri window under Xvfb.

## Post-launch backlog (tracked in 13-use-case-coverage.md)

Typed `Recording` contract, GroupKFold/embargo splits, adapter cancellation/back-pressure, token-level decode outputs.
