# 06 — API Specification

These docs describe the open-source extensions built on Meta's [Universal Brain Model](https://aidemos.atmeta.com/universal-brain/blog/) — the foundation model for EEG, MEG, iEEG, fMRI and fNIRS announced with the 74-task NeuralBench benchmark.

## Tauri commands (`invoke`)

| Command               | Args                 | Returns                      |
| --------------------- | -------------------- | ---------------------------- |
| `worker_health`       | —                    | `WorkerHealth`               |
| `worker_start`        | —                    | `()`                         |
| `worker_stop`         | —                    | `()`                         |
| `worker_restart`      | —                    | `()`                         |
| `engine_call`         | `method, params`     | engine result (JSON)         |
| `system_stats`        | —                    | `SystemStats`                |
| `list_projects`       | —                    | `Project[]`                  |
| `create_project`      | `name, root_path`    | `Project`                    |
| `open_project_dialog` | —                    | `path?`                      |
| `read_binary_file`    | `path` (`.npy` only) | `Response` (bytes)           |
| `pick_recording_file` | —                    | `path?` (MNE formats filter) |

Events: `engine-event` → `EngineEvent` (listen via `onEngineEvent`).

## Engine RPC (`engine_call` / `worker.METHODS`)

System: `ping`, `health`, `jobs.cancel`.

Datasets: `datasets.list_recordings`, `datasets.import_file`,
`datasets.inspect`, `datasets.validate`, `datasets.preprocess`,
`datasets.fetch`, `datasets.fetchers`, `datasets.preview`.

Models: `models.catalogue`, `models.status`, `models.download`,
`models.inference`.

Analytics / brain: `embeddings.list`, `analytics.pca`, `analytics.umap`,
`analytics.tsne`, `analytics.cluster`, `analytics.bandpower`,
`brain.sensors`, `brain.surfaces`.

Experiments: `experiments.run`, `experiments.list`, `experiments.compare`.

Benchmarks / reports: `benchmarks.info`, `benchmarks.run`,
`benchmarks.list`, `reports.export`, `reports.list`.

Per-method params and return shapes live in
`packages/landing/md/docs/api-reference/engine-methods.md` (mirrored by the
`METHODS` table in `packages/engine/src/universal_brain_engine/worker.py`).

Requests are line-delimited JSON `{id, method, params}`; responses
`{id, result}` or `{id, error}`. Unknown methods return an error
result, never crash the worker.
