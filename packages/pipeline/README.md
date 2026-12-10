# universal-brain-flow

Scientific SDK + CLI for neuroscience pipelines built on
[Universal Brain](https://github.com/facebookresearch/universal-brain)
embeddings — the open model announced in Meta's
[Universal Brain Model blog post](https://aidemos.atmeta.com/universal-brain/blog/)
(113k hours of recordings, five devices, 74-task NeuralBench). Python package `universal_brain_flow`, CLI `ubflow`.

The SDK is a thin orchestration layer over `universal-brain-engine`
(`packages/engine`) — every stage calls an already-tested engine function;
no algorithms are duplicated here. The desktop app (`packages/desktop`)
consumes the same engine through its stdio worker.

## Install

```bash
cd packages/pipeline
uv sync          # creates .venv, installs engine path-dep
```

## SDK

```python
from universal_brain_flow import Dataset, Pipeline

ds = Dataset.open("recording_raw.fif")
print(ds.info["sfreq"], ds.valid)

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
# → writes ./ubflow_out/experiment.json (id, status, dataset sha256,
#   stage outputs, software versions)
```

Stages: `validate`, `preprocess`, `features`, `embed`, `pca`, `umap`,
`tsne`, `cluster`, `experiment`. `preprocess` writes a new `.fif` and
feeds `data_path` downstream; `features` (bandpower) and `embed` write
`.npy` outputs that feed `pooled_path` into the analysis/experiment
stages; `embed` needs a Universal Brain checkpoint (first run downloads
from Hugging Face).

## CLI

```bash
ubflow dataset inspect  recording_raw.fif
ubflow dataset validate recording_raw.fif        # exit 1 if invalid
ubflow preprocess recording_raw.fif pre.fif --highpass 0.5 --lowpass 40 --tmax 120
ubflow pipeline --stages validate,embed --dataset recording_raw.fif --out out/
ubflow pipeline --config examples/pipeline.yaml
ubflow analysis pca embeddings/xxx_mean.npy --components 3 --out ./pca_out
ubflow analysis umap embeddings/xxx_mean.npy --components 2
ubflow analysis cluster embeddings/xxx_mean.npy --clusters 4
ubflow experiment run --project-root . --embedding embeddings/xxx_mean.npy
ubflow experiment list .
ubflow experiment compare ./out_a ./out_b
ubflow experiment show ./out_a
ubflow export --from ./out_a --to ./bundle
```

## Layout

| Path                                   | What                                            |
| -------------------------------------- | ----------------------------------------------- |
| `src/universal_brain_flow/dataset.py`  | `Dataset` — inspect + validate wrapper          |
| `src/universal_brain_flow/pipeline.py` | `Pipeline` — stage runner + experiment record   |
| `src/universal_brain_flow/cli.py`      | `ubflow` argparse CLI                           |
| `examples/pipeline.yaml`               | example stage config                            |
| `tests/`                               | pytest (embed stage stubbed — needs checkpoint) |

## Checks

```bash
make test   # pytest
make lint   # ruff
```

## Extending

Register custom pipeline stages:

```python
from universal_brain_flow import Pipeline, register_stage


def bandpower(ctx):
    # ctx has dataset, data_path, out_dir, pooled_path, params
    return {"features": "..."}  # JSON-serialisable


register_stage("bandpower", bandpower)
Pipeline([{"name": "bandpower", "params": {...}}]).run("rec.fif", "out/")
```

Stages may update `ctx["data_path"]` (like `preprocess`) or
`ctx["pooled_path"]` (like `embed`) to feed downstream stages.
