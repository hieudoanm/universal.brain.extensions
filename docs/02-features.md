# 02 — Features

These docs describe the open-source extensions built on Meta's [Universal Brain Model](https://aidemos.atmeta.com/universal-brain/blog/) — the foundation model for EEG, MEG, iEEG, fMRI and fNIRS announced with the 74-task NeuralBench benchmark.

## Workspaces

The sidebar (`NAV_ITEMS`) defines seven workspaces; all are implemented:

| Workspace         | Route          | Status      |
| ----------------- | -------------- | ----------- |
| Overview          | `/`            | Implemented |
| Data Explorer     | `/data`        | Implemented |
| Brain Explorer    | `/brain`       | Implemented |
| Model Laboratory  | `/models`      | Implemented |
| Experiment Studio | `/experiments` | Implemented |
| Visual Analytics  | `/analytics`   | Implemented |
| Research Reports  | `/reports`     | Implemented |

## Implemented behaviour

- **Project lifecycle**: list/create/open via native dialogs; persisted
  by the Rust `ProjectStore`.
- **Engine supervision**: start/stop/restart worker, health polling,
  generic `engine_call` RPC bridge.
- **Datasets**: `datasets.list_recordings`, `datasets.import_file`,
  `datasets.inspect`, `datasets.preview` (decimated `.npy` previews for
  fast rendering).
- **Models**: `models.catalogue`/`status`/`download`/`inference` —
  checkpoint management and embedding extraction with progress events.
- **Visual analytics / brain**: `embeddings.list`, `analytics.pca`,
  `brain.sensors`, `brain.surfaces` (3D sensor positions and cortical
  meshes).
- **Experiments**: `experiments.run`/`list` — leakage-safe splits,
  sklearn decoders, persisted run records.
- **Benchmarks/reports**: `benchmarks.info`/`run`/`list` (NeuralBench
  integration) and `reports.export`/`list`.
- **System monitor**: CPU/memory/GPU/disk stats in the status bar.
- **Command palette**: global action/search entry point.
