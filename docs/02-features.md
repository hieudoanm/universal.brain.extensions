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

### Studio (`packages/desktop`)

- **Project lifecycle**: list/create/open via native dialogs; persisted by the Rust `ProjectStore`.
- **Engine supervision**: start/stop/restart worker, health polling, generic `engine_call` RPC bridge, `jobs.cancel`.
- **Datasets**: `datasets.list_recordings`, `import_file`, `inspect`, `validate`, `preview` (decimated `.npy` previews), plus `datasets.preprocess` (filter/resample/crop → new `.fif`), `datasets.fetch`/`fetchers` (public dataset downloads).
- **Models**: `models.catalogue`/`status`/`download`/`inference` — checkpoint management and embedding extraction with progress events.
- **Visual analytics / brain**: `embeddings.list`, `analytics.pca`, `analytics.umap`, `analytics.tsne`, `analytics.cluster`, `analytics.bandpower`, `brain.sensors`, `brain.surfaces` (PCA/UMAP/t-SNE/ cluster explorer, 3D sensor positions and cortical meshes).
- **Experiments**: `experiments.run`/`list`/`compare` — leakage-safe splits (block/group/random), sklearn decoders, CV folds, persisted run records with metric diffs.
- **Benchmarks/reports**: `benchmarks.info`/`run`/`list` (NeuralBench integration) and `reports.export`/`list` (md/html/pdf/json).
- **System monitor**: CPU/memory/GPU/disk stats in the status bar.
- **Command palette**: global action/search entry point.
- **E2E screenshots**: `e2e/screenshots.spec.ts` captures numbered workspace PNGs; `scripts/app-screenshot.sh` + the `app-screenshot` CI job capture the real Tauri window under Xvfb.

### Pipeline (`packages/pipeline`)

- **SDK**: `Dataset.open` (info/validation/sha256), `Pipeline(stages)` with built-ins `validate → preprocess → features → embed → pca/umap/tsne → cluster → experiment`, `register_stage` for custom stages, `load_record`/`compare` for run records.
- **CLI**: `ubflow dataset|preprocess|analysis|experiment|export|pipeline` subcommands; YAML stage configs; exit codes 0/1/2.

### Contract (`packages/contract`)

- `universal-brain-contract` — `StreamChunk`/`Event` dataclasses + `RingBuffer`; the typed window every adapter emits via `read_chunk()` and the engine consumes. Numpy-only.

### Adapters (`packages/adapters`)

- `universal-brain-adapter-lsl` — any Lab Streaming Layer stream.
- `universal-brain-adapter-brainflow` — any BrainFlow board.
- `universal-brain-adapter-openbci` — named OpenBCI presets + `ubci-list`.
- Shared `Source` interface: `start`/`stop`/`read(n)` → `(channels, samples)` float32 windows + `read_chunk()` → `StreamChunk`, over a ~30 s shared `RingBuffer` with `dropped_samples` accounting.

### Landing (`packages/landing`)

- Static export: home, `/downloads` (x86_64 + ARM sections), `/docs` (sidebar/TOC/search over `md/docs/`), `/blog` (posts over `md/blog/`).
- Study posts ship runnable Jupyter notebooks (`notebooks/blog/`).
