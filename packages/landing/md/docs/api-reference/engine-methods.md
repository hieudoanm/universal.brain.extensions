---
order: 7
---

# Engine methods

All methods are dispatched by the `METHODS` table in `packages/engine/src/universal_brain_engine/worker.py`. `params` keys are snake_case; `project_root` is required by project-scoped methods.

## System

| Method        | Params   | Returns                                  |
| ------------- | -------- | ---------------------------------------- |
| `ping`        | —        | liveness payload                         |
| `health`      | —        | python version, package versions, status |
| `jobs.cancel` | `job_id` | cancellation acknowledgement             |

## Datasets

| Method                     | Params                                                                                          | Returns                                                                   |
| -------------------------- | ----------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------- |
| `datasets.list_recordings` | `project_root`                                                                                  | recording entries in the project                                          |
| `datasets.import_file`     | `project_root`, `source_path`                                                                   | imported recording entry                                                  |
| `datasets.inspect`         | `path`                                                                                          | recording metadata (channels, types, units, sfreq, duration, annotations) |
| `datasets.validate`        | `path`                                                                                          | validation report (`valid`, `errors`, `info`)                             |
| `datasets.preprocess`      | `path`, `out_path`, `lowpass?`, `highpass?`, `resample?`, `tmin?`, `tmax?`, `interpolate_bads?` | filtered/resampled `.fif` + result                                        |
| `datasets.fetch`           | `name`                                                                                          | downloaded public dataset path                                            |
| `datasets.fetchers`        | —                                                                                               | available dataset fetchers                                                |
| `datasets.preview`         | `path`, `channel_names?`, `t_start?`, `t_end?`, `max_samples?` (default 4000)                   | downsampled `.npy` trace + meta                                           |

## Models

| Method             | Params                                                                                                                                           | Returns                                                                                                                                                                                                                     |
| ------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `models.catalogue` | —                                                                                                                                                | available model sizes                                                                                                                                                                                                       |
| `models.status`    | —                                                                                                                                                | download/install state per size                                                                                                                                                                                             |
| `models.download`  | `size`                                                                                                                                           | download result; streams `models.download.progress`                                                                                                                                                                         |
| `models.inference` | `recording_path`, `size`, `device`, `starts?`, `duration?` (modality default: 8 s EEG/MEG/iEEG, 16 s fMRI/fNIRS), `max_windows?` (32), `job_id?` | predictions; streams `models.inference.progress`; artefacts land in immutable `embeddings/run_<ts>_<id>/` dirs with a sha256 manifest; result includes `modality_hint`/`modality_mismatch`/`sfreq`/`sfreq_warning`/`run_id` |

## Streaming (live acquisition)

Adapters are optional installs — the engine lazy-imports `universal_brain_lsl` / `universal_brain_brainflow` / `universal_brain_openbci`. `stream.adapters` reports which are importable; `connect` fails with an install hint otherwise.

| Method              | Params                                                                                                                                                                                                  | Returns                                                                                                                            |
| ------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------- |
| `stream.adapters`   | —                                                                                                                                                                                                       | per-adapter availability + install hint                                                                                            |
| `stream.connect`    | `adapter` (`lsl`/`lsl-coord`/`brainflow`/`openbci`), `params?` (adapter ctor kwargs: `stream_name`, `marker_name`, `board_id`, transports, `max_buffer_s`…)                                             | `stream_id` + channel/sfreq/state info                                                                                             |
| `stream.state`      | `stream_id`                                                                                                                                                                                             | §11.4 status: state, sfreq, channels, buffer health, drops, `last_error`                                                           |
| `stream.read`       | `stream_id`, `samples?`, `timeout?` (1.0)                                                                                                                                                               | newest `StreamChunk` as JSON (`data` = nested lists) + state — snapshot semantics, does not consume                                |
| `stream.read_new`   | `stream_id`, `samples?`, `timeout?` (1.0)                                                                                                                                                               | incremental read: only samples not yet delivered to this session's cursor + `first/next_sequence`, `dropped_samples`, `contiguous` |
| `stream.infer`      | `stream_id`, `size`, `device`, `window_s?` (modality default), `overlap?` (0), `max_wait_s?` (30), `gap_policy?` (`split`; `reject`/`allow`), `on_discontinuity?` (`discard_pending`; `stop`/`segment`) | pooled embedding (flat list), `token_dim`, `tokens_shape`, §6.4 `latency` breakdown, window provenance, discontinuity log          |
| `stream.disconnect` | `stream_id`                                                                                                                                                                                             | stops the source, drops the session                                                                                                |

Reliability semantics — incremental reads, discontinuity policies, epoch/marker alignment, provenance — are documented in [Streaming reliability](../concepts/streaming.md).

## Analytics / brain

| Method                | Params                                                                                   | Returns                            |
| --------------------- | ---------------------------------------------------------------------------------------- | ---------------------------------- |
| `embeddings.list`     | `project_root`                                                                           | stored embedding files             |
| `analytics.pca`       | `path`, `n_components?` (3)                                                              | PCA projection of embeddings       |
| `analytics.umap`      | `path`, `n_components?` (2), `n_neighbors?` (15), `min_dist?` (0.1), `random_state?` (0) | UMAP projection of embeddings      |
| `analytics.tsne`      | `path`, `n_components?` (2), `perplexity?` (30.0), `random_state?` (0)                   | t-SNE projection of embeddings     |
| `analytics.cluster`   | `path`, `n_clusters?` (4), `random_state?` (0)                                           | KMeans cluster labels              |
| `analytics.bandpower` | `path`, `out_dir?`, `window_s?` (4.0), `max_windows?`                                    | bandpower features → `.npy`        |
| `brain.sensors`       | `path`                                                                                   | sensor/channel layout for 3D views |
| `brain.surfaces`      | `mesh?` (`fsaverage5`)                                                                   | cortical surface meshes            |

## Experiments

| Method                | Params                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      | Returns                                                            |
| --------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------ |
| `experiments.run`     | `project_root`, `embedding_path`, `model?` (`logistic_regression`), `split?` (`block`), `test_size?` (0.25), `seed?` (0), `labels?` (list or path to `.npy`/text file), `label_source?` (`events`; `synthetic` = smoke test only, flagged in record), `include_codes?`, `event_policy?` (`majority_overlap`, `onset`, `overlap`, `nearest`), `groups?`, `cv_folds?` (0), `embargo_windows?` (0), `validation?` (`random`/`stratified`/`group`/`group_kfold`/`temporal` — explicit strategy, fails clearly if unsatisfiable) | run record with metrics, `task`, `synthetic`, `event_policy`, `cv` |
| `experiments.list`    | `project_root`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              | past experiment runs                                               |
| `experiments.compare` | `project_root`, `a`, `b`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    | metric diff between two runs                                       |

## Benchmarks / reports

| Method            | Params                                                                                          | Returns                                         |
| ----------------- | ----------------------------------------------------------------------------------------------- | ----------------------------------------------- |
| `benchmarks.info` | —                                                                                               | devices, tasks, models, suites, hardware (CUDA) |
| `benchmarks.run`  | `project_root`, `device`, `tasks`, `models?`, `datasets?`, `debug?` (true), `download?` (false) | benchmark run record                            |
| `benchmarks.list` | `project_root`                                                                                  | past benchmark runs                             |
| `reports.export`  | `project_root`, `record_path`, `format?` (`markdown`)                                           | exported report file                            |
| `reports.list`    | `project_root`                                                                                  | report files in the project                     |

## Events

Progress methods emit events (see [Engine protocol](../guides/engine-protocol.md)):

- `models.download.progress` — `{repo, done, total, size}`
- `models.inference.progress` — `{stage, fraction, detail}` + `job_id`
