# Universal Brain Extensions

Neuroscience research runs on fragmented tooling: recordings in one app, preprocessing in scripts, foundation models in notebooks, analysis in spreadsheets, write-ups somewhere else. **Universal Brain Extensions (UBX)** is an extensible, open-source platform that brings the whole workflow — import, validate, preprocess, model inference, analysis, evaluation, reporting — into reproducible components built on Meta's [Universal Brain Model](https://aidemos.atmeta.com/universal-brain/blog/): one foundation model for **EEG, MEG, iEEG, fMRI and fNIRS** (113k hours of recordings, 74-task NeuralBench), via [`facebookresearch/universal-brain`](https://github.com/facebookresearch/universal-brain) and `facebook/universal-brain-*` checkpoints on Hugging Face.

The repo ships four components plus a docs site:

| Package             | What it is                                                       |
| ------------------- | ---------------------------------------------------------------- |
| `packages/engine`   | **Engine** — `universal_brain_engine`, the shared Python backend |
| `packages/pipeline` | **Pipeline** — `universal_brain_flow` SDK + `ubflow` CLI         |
| `packages/adapters` | **Adapters** — live EEG acquisition (LSL / OpenBCI / BrainFlow)  |
| `packages/desktop`  | **Studio** — Tauri 2 desktop workbench (React 19 + Rust)         |
| `packages/landing`  | **Site** — static Next.js page: downloads, `/docs`, `/blog`      |

## Engine — the shared foundation

![Engine architecture](assets/diagrams/png/01-engine.png)

`packages/engine` (`universal_brain_engine`) is the scientific backend underneath everything else: MNE/NIfTI/CIFTI readers, the Universal Brain processor/encoder, sklearn experiment runner (block/group/random splits, GroupKFold CV, embargo), PCA/UMAP/t-SNE/cluster/bandpower analytics, NeuralBench runner and report export (md/html/pdf/json).

Consumers reach it two ways. Studio goes through a supervised **stdio JSONL worker** — newline-delimited `{"id","method","params"}` requests, `{"id","result"|"error"}` responses, `{"event": …}` progress events — spawned by the Rust shell. Pipeline imports the same functions in-process. There is no HTTP server.

```text
request : {"id": 1, "method": "health", "params": {}}
response: {"id": 1, "result": {…}}  |  {"id": 1, "error": "…"}
event   : {"event": {"type": "models.download.progress", "data": {…}}}
```

See `packages/engine/README.md` for the full method surface.

## Pipeline — the scientific core

![Pipeline architecture](assets/diagrams/png/02-pipeline.png)

`packages/pipeline` (`universal_brain_flow`, CLI `ubflow`) is the headless, reproducible path: a Python SDK and CLI that run composable stages — `validate → preprocess → features/embed → pca/umap/tsne/cluster → experiment` — over the engine, in-process. It runs from a notebook, a script or CI, without the desktop app, and every run writes an `experiment.json` record (dataset SHA-256, stage params/outputs, software versions) that can be reloaded, diffed and exported.

```python
from universal_brain_flow import Dataset, Pipeline

record = Pipeline([
    {"name": "validate"},
    {"name": "embed", "params": {"model_size": "tiny", "device": "meg"}},
    {"name": "experiment", "params": {"model": "logistic_regression",
                                     "split": "block"}},
]).run("recording_raw.fif", "./out")
```

```bash
ubflow dataset fetchers && ubflow dataset fetch <name>
ubflow preprocess rec.fif pre.fif --highpass 0.5 --lowpass 40
ubflow pipeline --config pipeline.yaml
ubflow experiment compare ./run_a ./run_b
```

Custom stages plug in via `register_stage(name, fn)`. See `packages/pipeline/README.md` and the [pipeline docs](https://hieudoanm.github.io/universal.brain.extensions/docs/pipeline/).

## Adapters — live acquisition

![BrainFlow adapter](assets/diagrams/png/03-adapter-brainflow.png)
![LSL adapter](assets/diagrams/png/04-adapter-lsl.png)
![OpenBCI adapter](assets/diagrams/png/05-adapter-openbci.png)

`packages/adapters` streams real EEG into the same `(channels, samples)` float32 contract the offline pipeline produces from files — the input a future real-time decoder consumes:

| Package                             | Source                                                                |
| ----------------------------------- | --------------------------------------------------------------------- |
| `universal-brain-adapter-lsl`       | Any Lab Streaming Layer stream (names + units + `dropped_samples`)    |
| `universal-brain-adapter-openbci`   | OpenBCI boards by name (`cyton`, `ganglion`, `wifi`, …) + `ubci-list` |
| `universal-brain-adapter-brainflow` | Any BrainFlow board by `BoardIds` value                               |

All share one interface — `start()`/`stop()`, `read(n)` → newest window or `None`, `sfreq`/`n_channels`/`channel_names`/`channel_units`/`dropped_samples` — over a bounded ~30 s ring buffer. Vendor SDKs are fakeable, so the whole suite tests without hardware. See `packages/adapters/README.md`.

## Studio — the interactive face

![Studio architecture](assets/diagrams/png/06-studio.png)

`packages/desktop` (`@ubx/desktop`) is a local-first desktop workstation that puts the whole pipeline behind a graphical UI: project management, recording import and validation, model catalogue + checkpoint downloads, embedding inference, PCA/UMAP/t-SNE/clustering, 3D sensor and cortical surface views, leakage-safe experiments, NeuralBench benchmarks and publication-ready reports — plus a live system monitor and command palette.

The frontend never does science: every operation is a typed call into the engine worker (`engineCall(method, params)` over a stdio JSONL protocol).

![Studio workspaces](assets/screenshots/e2e/01-overview.png)
![Data Explorer](assets/screenshots/e2e/02-data-explorer.png)
![Brain Explorer](assets/screenshots/e2e/03-brain-explorer.png)
![Model Laboratory](assets/screenshots/e2e/04-models.png)
![Experiments](assets/screenshots/e2e/05-experiments.png)
![Analytics](assets/screenshots/e2e/06-analytics.png)
![Reports](assets/screenshots/e2e/07-reports.png)

Screenshots are captured automatically in CI — the workspace set by the Playwright e2e suite (mocked IPC), and the real Tauri window under Xvfb:

![Studio app window](assets/screenshots/app/app.png)

Refresh them locally with `./assets/get-screenshots.sh`.

## Landing — site & docs

`packages/landing` (`@ubx/landing`) is a Next.js static export deployed to GitHub Pages: the downloads page (x86_64 + ARM bundles), `/docs` — a searchable, sidebar-navigated rendering of `md/docs/` — and `/blog` with worked example studies, one per modality, each mapped to a runnable Jupyter notebook in `notebooks/blog/`.

## Repository layout

```text
docs/                  product/architecture spec (00–13, internal)
assets/                branding SVGs, rasterise/sync scripts, CI screenshots
scripts/               setup.sh · check.sh · install.sh · install-local.sh · app-screenshot.sh
.github/workflows/     ci-release.yaml (checks, bundles, wheels, release)
                       ci-landing.yaml (Pages deploy)
                       security.yml
notebooks/blog/        runnable study notebooks behind the blog posts
```

## Quickstart

```sh
./scripts/setup.sh     # pnpm install + uv sync — once
pnpm tauri dev         # full desktop app (Rust shell + engine worker)
pnpm landing:dev       # docs site
cd packages/pipeline && uv sync && uv run ubflow --help
./scripts/check.sh     # every local gate CI runs
```

Prereqs: Node 26 (`.nvmrc`), pnpm 12 (`packageManager`), Rust stable, `uv`, and platform Tauri deps for desktop builds.

## Packaging & releases

```sh
pnpm tauri build       # → packages/desktop/src-tauri/target/release/bundle/
```

On every push to `master`, `ci-release.yaml` builds six desktop bundles — macOS/Windows/Linux × x86_64/ARM — renames them to `ubx-<os>-<arch>.*`, publishes Python wheels for engine/pipeline/adapters, and updates the rolling `latest` GitHub release. Users install with:

```sh
curl -fsSL https://raw.githubusercontent.com/hieudoanm/universal.brain.extensions/master/scripts/install.sh | sh
```

or `scripts/install-local.sh` to build from a checkout.

The engine ships inside the bundle as a resource; on first launch `uv run` creates the environment (~2 GB of scientific deps). Model weights and datasets download on demand from Hugging Face / MNE fetchers.

shortcut: no embedded Python runtime — requires `uv` (or python3+deps) on the host. Upgrade path: bundle a standalone CPython via PyInstaller/briefcase when distribution to non-dev machines matters.

## Python packages

`packages/{engine,pipeline,adapters/*}` are `uv` projects pinned to Python 3.15.2 (`.python-version` per package), each with its own `uv.lock`, ruff and pytest — all gated at ≥80% coverage in CI. Wheels are published on the `latest` release; install in dependency order (engine → flow, brainflow-adapter → openbci-adapter), e.g. `uv pip install engine-*.whl flow-*.whl`.

## Contributing

- `AGENTS.md` — repo conventions (engine protocol, `.npy`-only data transfer, per-package rules in each `packages/*/AGENTS.md`)
- `CONTRIBUTING.md` — dev setup and PR flow
- `docs/` — the product spec this codebase is built to
- Commit style: Conventional Commits (enforced by commitlint + Husky)

## License

MIT — see `LICENSE`.
