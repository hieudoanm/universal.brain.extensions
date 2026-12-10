# 10 — Implementation Plan

These docs describe the open-source extensions built on Meta's [Universal Brain Model](https://aidemos.atmeta.com/universal-brain/blog/) — the foundation model for EEG, MEG, iEEG, fMRI and fNIRS announced with the 74-task NeuralBench benchmark.

All planned phases have landed; check `02-features.md` for the workspace
status table. Phase numbers follow the original delivery plan.

## Phase 1 — Shell (done)

Tauri window, sidebar navigation, status bar, command palette, project
store, worker supervision, system stats, `studio` theme.

## Phase 2 — Datasets (done)

Engine `datasets.*` RPC: list/import/inspect recordings (MNE formats),
decimated `.npy` previews, `read_binary_file` + `pick_recording_file`
commands, and the Data Explorer UI.

## Phase 3 — Models (done)

Model Laboratory: UB catalogue, checkpoint download manager,
`models.inference` → `.npy` embeddings.

## Phase 4 — Visual Analytics + Brain Explorer (done)

`embeddings.list`, `analytics.pca`, `brain.sensors`, `brain.surfaces`;
PCA view and 3D sensor/surface rendering.

## Phase 5 — Experiments (done)

Experiment Studio: leakage-safe splits (block/group), sklearn decoders,
persisted `ExperimentRecord`s, `experiments.run`/`list`.

## Phase 6 — Benchmarks & Reports (done)

NeuralBench integration (`benchmarks.info`/`run`/`list`) and report
export (`reports.export`/`list`).

## Phase 7 — Distribution (done)

Engine source bundled as a Tauri resource; `tauri build` produces
`.app`/`.dmg`, `.deb`/`.AppImage`, NSIS/MSI bundles;
`scripts/install-local.sh` installs from a checkout and
`scripts/install.sh` fetches release artifacts.
