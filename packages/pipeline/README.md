# universal-brain-flow (`universal_brain_flow`, CLI `ubflow`)

Headless scientific SDK + CLI for pipelines built on Meta's [Universal Brain Model](https://aidemos.atmeta.com/universal-brain/blog/) — the foundation model for EEG, MEG, iEEG, fMRI and fNIRS (113k hours of recordings, 74-task NeuralBench).

`universal_brain_flow` is a **thin orchestration layer** over `universal-brain-engine` (`packages/engine`, a `uv` path dependency). Every pipeline stage calls an already-tested engine function — no algorithms are duplicated here. The desktop app (`packages/desktop`) consumes the same engine through its stdio JSONL worker; the pipeline calls it in-process.

Use it when you want reproducible, scriptable science **without** the desktop app: notebooks, batch jobs, CI, or a `ubflow` one-liner in a shell.

![Pipeline architecture](../../assets/diagrams/png/02-pipeline.png)

## Install

```bash
cd packages/pipeline
uv sync    # creates .venv, installs engine path-dep (first sync pulls torch — slow once)
```

Or as a dependency of your own project:

```toml
# pyproject.toml
dependencies = ["universal-brain-flow"]

[tool.uv.sources]
universal-brain-flow = { path = "/path/to/universal.brain.extensions/packages/pipeline" }
```

Requires Python **3.15.2** (pinned by `.python-version` and `requires-python`).

## Quickstart — SDK

```python
from universal_brain_flow import Dataset, Pipeline

ds = Dataset.open("recording_raw.fif")
print(ds.info["sfreq"], ds.valid)   # metadata + validation report

record = Pipeline(
    [
        {"name": "validate"},
        {"name": "embed", "params": {"model_size": "tiny", "device": "meg"}},
        {"name": "pca", "params": {"components": 3}},
        {
            "name": "experiment",
            "params": {
                "model": "logistic_regression",
                "split": "block",
                "label_source": "index",
            },
        },
    ]
).run("recording_raw.fif", "./ubflow_out")
# → ./ubflow_out/experiment.json
```

`Pipeline.run` writes a self-describing **`experiment.json`** record — dataset SHA-256, per-stage params and outputs, software versions — on success _and_ on failure (the exception is re-raised after the record is written). Reload it with `load_record`, diff two runs with `compare`:

```python
from universal_brain_flow import load_record, compare

rec = load_record("./ubflow_out")
diff = compare("./run_a", "./run_b")   # {metrics: {name: {a, b, delta}}}
```

## Stages

Stages are ordered dicts `{"name": ..., "params": {...}}`; unknown names raise `ValueError` at `Pipeline(...)` construction. A run threads a context dict through the stages:

| Context key   | Set by             | Meaning                                                    |
| ------------- | ------------------ | ---------------------------------------------------------- |
| `dataset`     | `run()`            | the opened `Dataset`                                       |
| `data_path`   | `run()`            | recording path; `preprocess` rewrites it to the new `.fif` |
| `pooled_path` | `features`/`embed` | `.npy` embedding consumed by analysis/experiment stages    |
| `out_dir`     | `run()`            | output directory (a `Path`)                                |

| Stage        | Engine call                         | Key params (defaults)                                                                                                                                                                  |
| ------------ | ----------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `validate`   | `datasets.recordings.validate`      | — fails the run if the recording is invalid                                                                                                                                            |
| `preprocess` | `datasets.preprocess.run`           | `lowpass`, `highpass`, `resample`, `tmin`, `tmax`, `interpolate_bads`, `out_name` (`preprocessed.fif`) — writes a new `.fif`, sets `data_path`                                         |
| `features`   | `analytics.features.bandpower`      | `window_s` (4.0), `max_windows` — writes `.npy`, sets `pooled_path`                                                                                                                    |
| `embed`      | `models.inference.run_inference`    | `model_size` (`tiny`), `device` (`eeg`), `duration` (8.0), `max_windows` (32) — needs a UB checkpoint (first run downloads from Hugging Face)                                          |
| `pca`        | `analytics.embeddings.pca`          | `components` (3), or `embedding` path override                                                                                                                                         |
| `umap`       | `analytics.embeddings.umap`         | `components` (2), `n_neighbors` (15), `min_dist` (0.1), `seed` (0)                                                                                                                     |
| `tsne`       | `analytics.embeddings.tsne`         | `components` (2), `perplexity` (30.0), `seed` (0)                                                                                                                                      |
| `cluster`    | `analytics.embeddings.cluster`      | `n_clusters` (4), `seed` (0) — KMeans                                                                                                                                                  |
| `experiment` | `experiments.runner.run_experiment` | `model` (`logistic_regression`), `split` (`block`\|`group`\|`random`), `test_size` (0.25), `label_source` (`index`\|`events`), `groups`, `cv_folds` (0), `embargo_windows` (0), `seed` |

`pca`/`umap`/`tsne`/`cluster`/`experiment` all accept `params["embedding"]` to point at an arbitrary `.npy` instead of the pooled path; `pca`/`umap`/ `tsne` also save `<name>_coords.npy` into `out_dir`.

## Quickstart — CLI (`ubflow`)

```bash
ubflow dataset inspect  recording_raw.fif          # metadata JSON
ubflow dataset validate recording_raw.fif          # exit 1 if invalid
ubflow dataset fetchers                            # list public datasets
ubflow dataset fetch <name>                        # download one

ubflow preprocess rec.fif pre.fif --highpass 0.5 --lowpass 40 --tmax 120

ubflow analysis pca     embeddings/xxx_mean.npy --components 3 --out ./pca_out
ubflow analysis umap    embeddings/xxx_mean.npy --components 2
ubflow analysis tsne    embeddings/xxx_mean.npy --perplexity 30
ubflow analysis cluster embeddings/xxx_mean.npy --clusters 4

ubflow experiment run --project-root . --embedding embeddings/xxx_mean.npy \
    --model logistic_regression --split block --label-source index
ubflow experiment list .
ubflow experiment show ./out_a
ubflow experiment compare ./out_a ./out_b

ubflow export --from ./out_a --to ./bundle          # copies .json/.npy/.csv/.md

ubflow pipeline --stages validate,embed,pca --dataset rec.fif --out out/
ubflow pipeline --config examples/pipeline.yaml
```

`ubflow pipeline` flags map onto stage params (`--model-size`, `--device`, `--duration`, `--max-windows`, `--components`, `--neighbors`, `--min-dist`, `--clusters`, `--perplexity`, `--window-s`, `--model`, `--split`, `--seed`). A YAML config takes `dataset`, `stages` (full param dicts), `out_dir` — see `examples/pipeline.yaml`. Exit codes: `0` ok, `1` validation/run failure, `2` usage error.

## Experiment record (`experiment.json`)

```json
{
  "id": "exp_…", "created_at": "…", "status": "completed|failed",
  "error": null, "duration_s": 12.3,
  "dataset": {"path": "…", "name": "…", "sha256": "…", "format": "…",
              "kind": "…", "sfreq": 250.0, "n_channels": 64, "duration_s": 300.0},
  "stages": [{"name": "embed", "params": {…}, "outputs": {…}}, …],
  "out_dir": "…",
  "versions": {"python": "…", "universal-brain-flow": "…",
               "universal-brain-engine": "…", "torch": "…"}
}
```

## Extending — custom stages

```python
from universal_brain_flow import Pipeline, register_stage


def bandpower(ctx):
    # ctx has dataset, data_path, out_dir, pooled_path, params
    return {"features": "…"}          # must be JSON-serialisable


register_stage("bandpower", bandpower)
Pipeline([{"name": "bandpower", "params": {…}}]).run("rec.fif", "out/")
```

The registry is process-global; a custom stage may set `ctx["data_path"]`/`ctx["pooled_path"]` to feed downstream stages. See `AGENTS.md` for the full contributor contract.

## Layout

| Path                                   | What                                             |
| -------------------------------------- | ------------------------------------------------ |
| `src/universal_brain_flow/dataset.py`  | `Dataset` — inspect + validate + SHA-256 wrapper |
| `src/universal_brain_flow/pipeline.py` | `Pipeline` — stage runner + record format        |
| `src/universal_brain_flow/cli.py`      | `ubflow` argparse CLI                            |
| `examples/pipeline.yaml`               | example stage config                             |
| `tests/`                               | pytest (embed stage stubbed — needs checkpoint)  |

## Checks

```bash
make test   # pytest
make lint   # ruff check + format
```

CI runs `ruff` + `pytest --cov-fail-under=80` (see `.github/workflows/ci-release.yaml`).

## Docs

Full docs live on the landing site under [`/docs/pipeline`](https://hieudoanm.github.io/universal.brain.extensions/docs/pipeline/) (source: `packages/landing/md/docs/pipeline/`).
