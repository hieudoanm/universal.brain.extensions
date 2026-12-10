# universal-brain-engine

Scientific engine for Universal Brain Extensions — a `uv`-managed Python
package extending Meta's
[Universal Brain Model](https://aidemos.atmeta.com/universal-brain/blog/)
into a full research workflow (datasets, preprocessing, embeddings,
experiments, benchmarks, reports). Spawned by the Tauri shell as a stdio
JSONL worker.

## Layout

```text
src/universal_brain_engine/
├── worker.py        # stdio JSONL loop: {"id","method","params"} → {"id","result"|"error"}
├── api/             # system methods (ping, health, brain.sensors/surfaces)
├── datasets/        # recording import/inspect/validate/preview/preprocess/fetch (MNE + NIfTI/CIFTI)
├── analytics/       # .npy embedding loading + PCA/UMAP/t-SNE/cluster + bandpower features
├── models/          # foundation-model catalogue, HF download manager, inference
├── experiments/     # sklearn experiment runner (splits, CV, metrics)
├── benchmarks/      # neuralbench benchmark runs
└── reports/         # experiment/benchmark report export (md, html, pdf, json)

tests/               # pytest suite — uv run pytest
```

## Commands

```bash
uv sync                          # create .venv from uv.lock
uv run pytest                    # tests
uv run ruff check .              # lint (must stay clean — CI gates on it)
uv run python -m universal_brain_engine.worker   # the worker the desktop app spawns
```

Heavy deps (torch, mne, sklearn, universal-brain, nilearn/nibabel) come from
`universal-brain`/`mne`/`numpy`; keep new deps pinned in `pyproject.toml` and
regenerate `uv.lock` with `uv lock`.
