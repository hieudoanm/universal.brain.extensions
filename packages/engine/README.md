# universal-brain-engine (`universal_brain_engine`)

The scientific engine for [Universal Brain Extensions](https://github.com/hieudoanm/universal.brain.extensions) (UBX) — a `uv`-managed Python package that extends Meta's [Universal Brain Model](https://aidemos.atmeta.com/universal-brain/blog/) (the foundation model for EEG, MEG, iEEG, fMRI and fNIRS; 113k hours of recordings, 74-task NeuralBench) into a full research workflow: dataset I/O, preprocessing, embeddings, dimensionality reduction, clustering, experiments, benchmarks and reports.

It is consumed two ways, both in-process:

- **Desktop app** (`packages/desktop`) — the Tauri Rust shell spawns `uv run python -m universal_brain_engine.worker`, a stdio JSONL worker, and proxies every call from the React frontend.
- **Pipeline** (`packages/pipeline`) — `universal_brain_flow` depends on this package by path and calls the same functions directly, no worker.

There is deliberately **no HTTP server and no ports** — the worker speaks newline-delimited JSON on stdin/stdout only.

![Engine architecture](../../assets/diagrams/png/01-engine.png)

## Worker protocol

One JSON object per line:

```text
request : {"id": <int>, "method": <str>, "params": <any>}
response: {"id": <int>, "result": <any>} | {"id": <int>, "error": <str>}
 event  : {"event": {"type": <str>, "data": <any>, "job_id"?: <str>}}
```

Rust owns the process lifecycle and correlates responses by `id`. Long operations (model downloads, inference, benchmark runs) emit `*.progress` events tagged with a `job_id`; `jobs.cancel` requests cancellation via a `contextvars` token checked between work units. Each request is handled on its own thread.

## Method surface (`METHODS` in `worker.py`)

| Group       | Methods                                                                                                        |
| ----------- | -------------------------------------------------------------------------------------------------------------- |
| jobs        | `jobs.cancel`                                                                                                  |
| system      | `ping`, `health`, `brain.sensors`, `brain.surfaces`                                                            |
| datasets    | `datasets.list_recordings`, `import_file`, `inspect`, `validate`, `preview`, `preprocess`, `fetch`, `fetchers` |
| models      | `models.catalogue`, `status`, `download`, `inference`                                                          |
| embeddings  | `embeddings.list`                                                                                              |
| analytics   | `analytics.pca`, `umap`, `tsne`, `cluster`, `bandpower`                                                        |
| experiments | `experiments.run`, `list`, `compare`                                                                           |
| benchmarks  | `benchmarks.info`, `run`, `list`                                                                               |
| reports     | `reports.export`, `list`                                                                                       |

The full contract (params, return shapes) is documented in `packages/landing/md/docs/api-reference/engine-methods.md` and mirrored by the `METHODS` table.

## Layout

```text
src/universal_brain_engine/
├── worker.py        # stdio JSONL loop + METHODS dispatch table
├── api/system.py    # ping, health, brain.sensors/surfaces
├── datasets/
│   ├── recordings.py  # ONLY file-parser boundary: MNE raw + NIfTI/CIFTI (nibabel)
│   ├── preprocess.py  # filter/resample/crop → new .fif
│   └── fetch.py       # public dataset downloaders (MNE fetchers)
├── analytics/
│   ├── embeddings.py  # .npy loading, PCA/UMAP/t-SNE/cluster
│   └── features.py    # bandpower features → pooled .npy
├── models/
│   ├── catalogue.py   # Universal Brain checkpoint catalogue
│   ├── manager.py     # Hugging Face download manager
│   └── inference.py   # run_inference → tokens + pooled .npy artefacts
├── experiments/runner.py  # leakage-safe splits, sklearn probes, CV, JSON records
├── benchmarks/runner.py   # neuralbench integration
└── reports/generator.py   # report export (md, html, pdf, json)

tests/               # pytest suite — uv run pytest
```

## Data flow rules

- **Large numeric data never crosses the worker protocol as JSON.** Handlers write `.npy` artefacts and return paths + metadata (see `models/inference.py`, `analytics/embeddings.py`). The frontend reads previews via the Rust `read_binary_file` command (`.npy`-only allowlist).
- **`datasets/recordings.py` is the only parser boundary.** New formats go there behind `_is_supported`; everything else consumes MNE `Raw`/arrays. It also emits typed `universal_brain_contract.StreamChunk`s via `read_chunk()` — the same contract the acquisition adapters produce.
- **Project layout**: engine functions take a `project_root` and read/write under `recordings/`, `datasets/`, `embeddings/`, `experiments/`, `reports/` subdirs — `list_recordings` scans only the first two.

## Install & commands

```bash
cd packages/engine
uv sync                          # create .venv from uv.lock (first sync pulls torch — slow once)
uv run pytest                    # tests
uv run ruff check .              # lint — CI gates on it
uv run ruff format --check .
uv run python -m universal_brain_engine.worker   # the worker the desktop app spawns
```

Or from the repo root via the pipeline: `cd packages/pipeline && uv sync` installs this package as a path dependency automatically.

Requires Python **3.15.2** (`.python-version` + `requires-python`).

## Dependencies

Runtime deps are pinned exactly in `pyproject.toml`:

- `universal-brain==0.1.1` — Meta's UB model (processor, encoder, checkpoint loading)
- `universal-brain-contract` — shared `StreamChunk`/`Event`/`RingBuffer` types (path dep on `../contract`)
- `mne==1.13.2` — EEG/MEG/iEEG recording I/O
- `numpy==2.5.5`, `umap-learn==0.6.0`
- `fpdf2==2.9.0` — PDF report export
- nibabel/nilearn/scikit-learn/torch arrive transitively via `universal-brain`/`mne`

Dev group: `pytest`, `pytest-cov`, `ruff`. Regenerate `uv.lock` with `uv lock` after any dep change.

## Testing & CI

`tests/` mirrors the module layout; tests use tmp dirs as project roots. CI (`.github/workflows/ci-release.yaml`) runs:

```bash
uv run ruff check packages/engine
uv run ruff format --check packages/engine
uv run pytest packages/engine/tests --cov=universal_brain_engine --cov-fail-under=80
```

Keep new modules under test — the 80% coverage gate is enforced.

## Extending

New capabilities are new `METHODS` entries in `worker.py` dispatching to a function in the right subpackage — never new entry points, never an HTTP route. Then mirror the method in `packages/landing/md/docs/api-reference/engine-methods.md` and add a test. See `AGENTS.md` for the contributor contract.
