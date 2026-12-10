---
order: 9
---

# SDK reference

```python
from universal_brain_flow import Dataset, Pipeline, register_stage
from universal_brain_flow.pipeline import compare, load_record
```

## `Dataset`

`Dataset.open(path, *, checksum_file=False)` wraps a recording file:

- `ds.info` — engine `datasets.inspect` metadata (sfreq, channels, duration, format/kind); empty dict if the file can't be read.
- `ds.validation` — engine `datasets.validate` report.
- `ds.valid` — boolean shortcut for CI-style gating.
- `ds.name` — basename of the recording.
- With `checksum_file=True` (the `Pipeline.run` default) the file's SHA-256 is computed once and stored in `info["sha256"]` for the experiment record.

## `Pipeline`

`Pipeline(stages)` takes an ordered list of stage dicts. Unknown stage names raise `ValueError` at construction, before any work runs.

`run(dataset_path, out_dir, *, checksum_file=True)` executes the stages in order and **always** writes `out_dir/experiment.json` — on success _and_ on failure (status `failed` + `error`), then re-raises the exception.

### Stages

| Stage        | Engine call           | Params                                                                                                                                                                                                                                                                                                                                                               |
| ------------ | --------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `validate`   | `datasets.validate`   | — (fails the run if the recording is invalid)                                                                                                                                                                                                                                                                                                                        |
| `preprocess` | `datasets.preprocess` | `lowpass`, `highpass`, `resample`, `tmin`, `tmax`, `interpolate_bads`, `out_name` (`preprocessed.fif`) — output becomes `data_path` for later stages                                                                                                                                                                                                                 |
| `features`   | `analytics.bandpower` | `window_s` (4.0), `max_windows` — writes `.npy` features, becomes `pooled_path`                                                                                                                                                                                                                                                                                      |
| `embed`      | `models.inference`    | `model_size` (`xtiny`/`tiny`/`small`/`base`), `device` (`eeg`/`meg`/`ieeg`/`fnirs`/`fmri`), `duration` (default: modality window — 8 s EEG/MEG/iEEG, 16 s fMRI/fNIRS), `max_windows`                                                                                                                                                                                 |
| `pca`        | `analytics.pca`       | `components` (3), `embedding` (override path)                                                                                                                                                                                                                                                                                                                        |
| `umap`       | `analytics.umap`      | `components` (2), `n_neighbors` (15), `min_dist` (0.1), `seed`                                                                                                                                                                                                                                                                                                       |
| `tsne`       | `analytics.tsne`      | `components` (2), `perplexity` (30.0), `seed`                                                                                                                                                                                                                                                                                                                        |
| `cluster`    | `analytics.cluster`   | `n_clusters` (4), `seed`                                                                                                                                                                                                                                                                                                                                             |
| `experiment` | `experiments.run`     | `model`, `split`, `test_size`, `seed`, `labels` (list or file path), `label_source` (`events` default; `synthetic` = smoke test only), `include_codes`, `event_policy` (`majority_overlap`/`onset`/`overlap`/`nearest`), `groups`, `cv_folds`, `embargo_windows`, `validation` (`random`/`stratified`/`group`/`group_kfold`/`temporal`), `embedding` (override path) |

`embed` writes `.npy` embedding artefacts; its pooled output path is carried forward in the run context as `pooled_path`, so `pca`/`umap`/`tsne`/`cluster`/ `experiment` work on it without re-embedding. `features` sets `pooled_path` the same way. Passing `params.embedding` to a downstream stage skips the hand-off and uses an explicit embedding file instead. `preprocess` sets `data_path`, so `embed`/`features` after it run on the cleaned recording.

The first `embed` run downloads the requested Universal Brain checkpoint from Hugging Face — expect a long first run, cached afterwards.

### Custom stages

`register_stage(name, fn)` adds a stage usable by name in `Pipeline`. The callable receives the run context (`dataset`, `data_path`, `out_dir`, `pooled_path`, `params`) and returns a JSON-serialisable dict; it may mutate the context to feed later stages.

```python
from universal_brain_flow import Pipeline, register_stage


def my_stage(ctx):
    return {"note": f"saw {ctx['data_path']}"}


register_stage("my_stage", my_stage)
Pipeline([{"name": "my_stage"}]).run("rec.fif", "out/")
```

### Serialising pipeline definitions

`Pipeline.to_dict()` returns `{"stages": [...]}` and `Pipeline.from_dict(cfg)` rebuilds a pipeline from it — the same shape a YAML `--config` file uses, so SDK and CLI stay in parity.

### Reading records back

- `load_record(out_dir)` — reload `experiment.json` from a run directory.
- `compare(dir_a, dir_b)` — diff the `experiment`-stage metrics of two runs; returns `{a, b, metrics: {name: {a, b, delta}}}`.

## The `experiment.json` record

```json
{
  "id": "exp_…",
  "created_at": "…",
  "status": "completed",
  "error": null,
  "duration_s": 12.34,
  "dataset": { "path": "…", "name": "…", "sha256": "…",
               "format": "…", "kind": "…", "sfreq": 0, "n_channels": 0,
               "duration_s": 0 },
  "stages": [ { "name": "embed", "params": {…}, "duration_s": 0.0,
                "outputs": {…} } ],
  "artifacts": [ { "path": "preprocessed.fif", "sha256": "…",
                   "size_bytes": 0 } ],
  "out_dir": "…",
  "versions": { "python": "…", "universal-brain-flow": "…",
                "universal-brain-engine": "…", "torch": "…" }
}
```

Every run is self-describing: which bytes went in (sha256), which stages ran with which params, what came out, and which software produced it.
