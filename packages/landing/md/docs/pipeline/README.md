---
order: 8
---

# Pipelines

`universal-brain-flow` (`packages/pipeline`) is the scriptable face of the scientific stack: a Python SDK and a `ubflow` CLI that run multi-stage neuroscience pipelines over Universal Brain embeddings.

It is a **thin orchestration layer** — every stage calls an engine function that is already tested and covered by the desktop app's worker. No algorithms are duplicated; the SDK exists so the same science can run from a notebook, a shell script or CI without the Tauri shell.

| Surface  | Use it for                                                |
| -------- | --------------------------------------------------------- |
| SDK      | Python scripts/notebooks — `Dataset` + `Pipeline` objects |
| `ubflow` | Shell one-liners and YAML-driven batch runs               |
| Desktop  | Interactive exploration of the same engine through the UI |

## Install

Wheels ship on every [release](https://github.com/hieudoanm/universal.brain.extensions/releases/latest):

```bash
uv venv && source .venv/bin/activate
uv pip install \
  https://github.com/hieudoanm/universal.brain.extensions/releases/latest/download/universal_brain_contract-0.0.1-py3-none-any.whl \
  https://github.com/hieudoanm/universal.brain.extensions/releases/latest/download/universal_brain_engine-0.0.1-py3-none-any.whl \
  https://github.com/hieudoanm/universal.brain.extensions/releases/latest/download/universal_brain_flow-0.0.1-py3-none-any.whl
```

To develop against the source instead: `cd packages/pipeline && uv sync` (installs the engine as a path dependency).

## Quickstart — SDK

```python
from universal_brain_flow import Dataset, Pipeline

ds = Dataset.open("recording_raw.fif")
print(ds.info["sfreq"], ds.valid)

record = Pipeline([
    {"name": "validate"},
    {"name": "embed", "params": {"model_size": "tiny", "device": "eeg"}},
    {"name": "pca", "params": {"components": 3}},
    {"name": "experiment", "params": {"model": "logistic_regression",
                                     "split": "block",
                                     "label_source": "index"}},
]).run("recording_raw.fif", "./ubflow_out")
# → ./ubflow_out/experiment.json
```

## Quickstart — CLI

```bash
ubflow dataset inspect  recording_raw.fif
ubflow dataset validate recording_raw.fif          # exit 1 if invalid
ubflow pipeline --stages validate,embed --dataset recording_raw.fif --out out/
ubflow pipeline --config examples/pipeline.yaml
```

## Contents

- [SDK reference](sdk.md) — `Dataset`, `Pipeline`, stages and the `experiment.json` record.
- [CLI reference](cli.md) — every `ubflow` command, flag and exit code.
