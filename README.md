# Universal Brain Extensions

Neuroscience research runs on fragmented tooling: recordings in one app, preprocessing in scripts, foundation models in notebooks, analysis in spreadsheets, write-ups somewhere else. **Universal Brain Extensions (UBX)** is an extensible, open-source platform that brings the whole workflow — import, validate, preprocess, model inference, analysis, evaluation, reporting — into reproducible components built on Meta's [Universal Brain Model](https://aidemos.atmeta.com/universal-brain/blog/): one foundation model for **EEG, MEG, iEEG, fMRI and fNIRS** (113k hours of recordings, 74-task NeuralBench), via [`facebookresearch/universal-brain`](https://github.com/facebookresearch/universal-brain) and `facebook/universal-brain-*` checkpoints on Hugging Face.

The repo ships six packages:

| Package             | What it is                                                                                                 |
| ------------------- | ---------------------------------------------------------------------------------------------------------- |
| `packages/engine`   | **Engine** — `universal_brain_engine`, the shared Python backend                                           |
| `packages/pipeline` | **Pipeline** — `universal_brain_flow` SDK + `ubflow` CLI                                                   |
| `packages/contract` | **Contract** — `universal_brain_contract`, shared neural-data types (`StreamChunk`, `Event`, `RingBuffer`) |
| `packages/adapters` | **Adapters** — live EEG acquisition (LSL / OpenBCI / BrainFlow)                                            |
| `packages/desktop`  | **Studio** — Tauri 2 desktop workbench (React 19 + Rust)                                                   |
| `packages/landing`  | **Site** — static Next.js page: downloads, `/docs`, `/blog`                                                |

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

## Contract — the shared data types

`packages/contract` (`universal-brain-contract`) is the numpy-only package everything else agrees on: `StreamChunk` — one window of `(channels, samples)` float32 data plus timestamps, channel names/types/units, events and subject/session provenance — `Event` markers, and the `RingBuffer` every adapter buffers through. Engine and all three adapters depend on it; it depends on nothing. See `packages/contract/README.md`.

## Adapter — LSL (`universal-brain-adapter-lsl`)

![LSL adapter](assets/diagrams/png/04-adapter-lsl.png)

`packages/adapters/lsl` (`universal_brain_lsl`) resolves any [Lab Streaming Layer](https://github.com/sccn/labstreaminglayer) stream — OpenBCI GUI, BrainFlow's LSL output, FieldTrip, Muse, Neuracle, recorded playback — into the shared acquisition contract: `start()`/`stop()`, `read(n)` → newest window or `None`, `read_chunk()` → a typed `universal_brain_contract.StreamChunk` (timestamps, channel metadata, events), `sfreq`/`n_channels`/`channel_names`/`channel_units`/`dropped_samples` over a bounded ~30 s `RingBuffer`.

```python
from universal_brain_lsl import LslSource

src = LslSource(stream_name="OpenBCI_GUI", stream_type="EEG")
src.start()
window = src.read(250)   # newest 250 samples/channel, or None on timeout
chunk = src.read_chunk(256)  # same window as a StreamChunk
```

Requires `pylsl` (pure-Python LSL bindings — `brew install liblsl` on macOS if the wheel can't find the library). See `packages/adapters/lsl/README.md`.

## Adapter — BrainFlow (`universal-brain-adapter-brainflow`)

![BrainFlow adapter](assets/diagrams/png/03-adapter-brainflow.png)

`packages/adapters/brainflow` (`universal_brain_brainflow`) streams any [BrainFlow](https://brainflow.org)-supported board — OpenBCI, Muse, Emotiv, Interaxon and more — into the same `(channels, samples)` float32 ring buffer and `StreamChunk` interface as the LSL adapter. Board support, firmware and drivers are BrainFlow's responsibility; hardware params (`serial_port`, `mac_address`, `ip_*`) pass straight through.

```python
from universal_brain_brainflow import BrainflowSource
from brainflow.board_shim import BoardIds

src = BrainflowSource(BoardIds.CYTON_BOARD, serial_port="/dev/tty.usbserial*")
src.start()
window = src.read(250)
```

See `packages/adapters/brainflow/README.md`.

## Adapter — OpenBCI (`universal-brain-adapter-openbci`)

![OpenBCI adapter](assets/diagrams/png/05-adapter-openbci.png)

`packages/adapters/openbci` (`universal_brain_openbci`) is the OpenBCI preset layer over the BrainFlow adapter: named boards (`cyton`, `cyton_daisy`, `ganglion`, WiFi variants — `ubci-list` prints the full map) instead of raw `BoardIds`. Same `Source` interface and `StreamChunk` output; install it together with the BrainFlow adapter wheel.

```python
from universal_brain_openbci import OpenBCISource

src = OpenBCISource("cyton_daisy")   # 16 channels over Daisy
src.start()
window = src.read(250)
```

```bash
ubci-list   # supported board names → BrainFlow board ids
```

See `packages/adapters/openbci/README.md` and the [adapter docs](https://hieudoanm.github.io/universal.brain.extensions/docs/adapters/).

## Studio — the interactive face

![Studio architecture](assets/diagrams/png/06-studio.png)

`packages/desktop` (`@ubx/desktop`) is a local-first desktop workstation that puts the whole pipeline behind a graphical UI: project management, recording import and validation, model catalogue + checkpoint downloads, embedding inference, PCA/UMAP/t-SNE/clustering, 3D sensor and cortical surface views, leakage-safe experiments, NeuralBench benchmarks and publication-ready reports — plus a live system monitor and command palette.

The frontend never does science: every operation is a typed call into the engine worker (`engineCall(method, params)` over a stdio JSONL protocol).

### Workspaces

Seven workspaces, one project. Each maps to engine methods — nothing is computed in the frontend.

#### Overview

Project landing page and health dashboard: engine worker status, Python/package versions, live system stats (CPU/GPU/disk) and shortcuts into the other workspaces.

![Studio workspaces](assets/screenshots/e2e/01-overview.png)

#### Data Explorer

Import recordings (MNE `.fif`/`.edf`/`.bdf`/`.set`, NIfTI, CIFTI), inspect metadata and channel info, validate files, and preview signals as downsampled `.npy` traces — all backed by `datasets.*` methods.

![Data Explorer](assets/screenshots/e2e/02-data-explorer.png)

#### Brain Explorer

3D visualisation of the recording's sensor layout and cortical surfaces — channel positions, region assignments and signal overlays rendered with react-three-fiber (`brain.sensors`/`brain.surfaces`).

![Brain Explorer](assets/screenshots/e2e/03-brain-explorer.png)

#### Model Laboratory

The Universal Brain model catalogue (xtiny → base × EEG/MEG/iEEG/fNIRS/fMRI), Hugging Face checkpoint downloads with progress events, and inference runs that turn recordings into `.npy` embedding artefacts (`models.*`, `embeddings.*`).

![Model Laboratory](assets/screenshots/e2e/04-models.png)

#### Experiment Studio

Leakage-safe decoder experiments on embeddings: sklearn models, block/group/random splits with embargo, cross-validation, persisted run records — plus the NeuralBench benchmark runner (`experiments.*`, `benchmarks.*`).

![Experiments](assets/screenshots/e2e/05-experiments.png)

#### Visual Analytics

Dimensionality reduction and clustering over embeddings — PCA, UMAP, t-SNE, KMeans, bandpower — rendered as interactive Plotly charts (`analytics.*`).

![Analytics](assets/screenshots/e2e/06-analytics.png)

#### Research Reports

Publication-ready report export from experiment/benchmark runs — markdown, HTML, PDF, CSV and JSON (`reports.export`).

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

On every push to `master`, `ci-release.yaml` builds six desktop bundles — macOS/Windows/Linux × x86_64/ARM — renames them to `ubx-<os>-<arch>.*`, publishes Python wheels for all six Python packages (contract, engine, pipeline, three adapters), and updates the rolling `latest` GitHub release. Users install with:

```sh
curl -fsSL https://raw.githubusercontent.com/hieudoanm/universal.brain.extensions/master/scripts/install.sh | sh
```

or `scripts/install-local.sh` to build from a checkout.

The engine ships inside the bundle as a resource; on first launch `uv run` creates the environment (~2 GB of scientific deps). Model weights and datasets download on demand from Hugging Face / MNE fetchers.

shortcut: no embedded Python runtime — requires `uv` (or python3+deps) on the host. Upgrade path: bundle a standalone CPython via PyInstaller/briefcase when distribution to non-dev machines matters.

## Python packages

`packages/{contract,engine,pipeline,adapters/*}` are `uv` projects pinned to Python 3.15.2 (`.python-version` per package), each with its own `uv.lock`, ruff and pytest — engine/pipeline/adapters gated at ≥80% coverage in CI. Wheels are published on the `latest` release; install in dependency order (contract → engine → flow, brainflow-adapter → openbci-adapter), e.g. `uv pip install contract-*.whl engine-*.whl flow-*.whl`.

## Contributing

- `AGENTS.md` — repo conventions (engine protocol, `.npy`-only data transfer, per-package rules in each `packages/*/AGENTS.md`)
- `CONTRIBUTING.md` — dev setup and PR flow
- `docs/` — the product spec this codebase is built to
- Commit style: Conventional Commits (enforced by commitlint + Husky)

## License

Code is MIT — see `LICENSE`. **Model weights are not**: the Universal Brain
checkpoints (`facebook/universal-brain-*` on Hugging Face) are released by
Meta under **CC BY-NC 4.0** — non-commercial research use only. Anything you
build on the weights inherits that constraint; the UBX code itself imposes
none.
