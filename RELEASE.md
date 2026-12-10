# universal.brain.extensions — latest build

Open-source extensions for Meta's [Universal Brain Model](https://aidemos.atmeta.com/universal-brain/) — one foundation model for EEG, MEG, iEEG, fMRI and fNIRS. This release ships five installable packages:

| Package      | Name                       | What it is                                                                                          |
| ------------ | -------------------------- | --------------------------------------------------------------------------------------------------- |
| **Engine**   | `universal_brain_engine`   | Shared scientific backend — readers, inference, experiments                                         |
| **Pipeline** | `universal_brain_flow`     | Python SDK + `ubflow` CLI for headless, reproducible runs                                           |
| **Contract** | `universal_brain_contract` | Shared neural-data types (`StreamChunk`, `Event`, `RingBuffer`) — a dependency of engine + adapters |
| **Adapters** | `universal_brain_*`        | Live EEG acquisition (LSL, OpenBCI, BrainFlow)                                                      |
| **Studio**   | `@ubx/desktop`             | Desktop research workstation (Tauri 2 + React + Python engine)                                      |

Pick what you need below — every section has install + a minimal working example. Full docs: <https://hieudoanm.github.io/universal.brain.extensions/docs/>.

---

## Engine — `universal_brain_engine`

The scientific backend everything else runs on: MNE/NIfTI/CIFTI readers, the Universal Brain processor + encoder, sklearn experiment runner (block/group/random splits, GroupKFold, embargo), PCA/UMAP/t-SNE/cluster/bandpower analytics, NeuralBench runner and report export (md/html/pdf/json). ~30 JSON-RPC methods (`datasets.*`, `models.*`, `embeddings.*`, `analytics.*`, `brain.*`, `experiments.*`, `benchmarks.*`, `reports.*`).

You normally don't call it directly — **Pipeline** and **Studio** consume it. Standalone, it is a stdio JSONL worker:

```sh
uv venv && source .venv/bin/activate
uv pip install universal_brain_contract-*.whl universal_brain_engine-*.whl   # wheels from this release, see below
python -m universal_brain_engine.worker       # speaks newline-delimited JSON on stdio
```

Requests look like `{"id": "1", "method": "datasets.inspect", "params": {"path": "rec.fif", "project_root": "."}}`; responses `{"id": "1", "result": …}`; long jobs stream `{"event": …}` progress. Full method/param reference: [Engine methods](https://hieudoanm.github.io/universal.brain.extensions/docs/api-reference/engine-methods/).

---

## Pipeline — `universal_brain_flow` + `ubflow`

The headless, reproducible path: a Python SDK and CLI that run composable stages — `validate → preprocess → embed → pca/umap/tsne/cluster → experiment` — over the engine in-process. Runs from a notebook, script or CI; every run writes an `experiment.json` record (dataset SHA-256, stage params/outputs, versions) that can be reloaded, diffed and exported.

### Install

```sh
# wheel + sdist are release assets — download them first (gh or the browser)
gh release download latest -R hieudoanm/universal.brain.extensions -p 'universal_brain_{contract,engine,flow}-*.whl' -D wheels

uv venv && source .venv/bin/activate
uv pip install wheels/universal_brain_contract-*.whl wheels/universal_brain_engine-*.whl wheels/universal_brain_flow-*.whl
# or point uv/pip straight at the assets:
#   uv pip install \
#     https://github.com/hieudoanm/universal.brain.extensions/releases/latest/download/universal_brain_contract-0.0.1-py3-none-any.whl \
#     https://github.com/hieudoanm/universal.brain.extensions/releases/latest/download/universal_brain_engine-0.0.1-py3-none-any.whl \
#     https://github.com/hieudoanm/universal.brain.extensions/releases/latest/download/universal_brain_flow-0.0.1-py3-none-any.whl
```

The engine and contract wheels are required — `universal-brain-flow` depends on `universal-brain-engine`, which depends on `universal-brain-contract`; none are on PyPI. Wheel filenames are versioned; check this release's asset list for current names.

### Quickstart — SDK

```python
from universal_brain_flow import Dataset, Pipeline

ds = Dataset.open("recording_raw.fif")
print(ds.info["sfreq"], ds.valid)

Pipeline([
    {"name": "validate"},
    {"name": "embed", "params": {"model_size": "tiny", "device": "eeg"}},
    {"name": "pca", "params": {"components": 3}},
    {"name": "experiment", "params": {"model": "logistic_regression",
                                     "split": "block", "label_source": "index"}},
]).run("recording_raw.fif", "./ubflow_out")   # → ./ubflow_out/experiment.json
```

### Quickstart — CLI

```bash
ubflow dataset inspect  recording_raw.fif
ubflow dataset validate recording_raw.fif          # exit 1 if invalid
ubflow pipeline --stages validate,embed --dataset recording_raw.fif --out out/
ubflow pipeline --config pipeline.yaml             # YAML-driven batch run
ubflow experiment run --project-root . --embedding emb_mean.npy
```

Docs: [Pipeline README](https://hieudoanm.github.io/universal.brain.extensions/docs/pipeline/) · [SDK](https://hieudoanm.github.io/universal.brain.extensions/docs/pipeline/sdk/) · [CLI](https://hieudoanm.github.io/universal.brain.extensions/docs/pipeline/cli/).

---

## Adapters — live EEG acquisition

Three packages that stream real EEG into the same `(channels, samples)` float32 ring-buffer contract the offline pipeline produces — the input a real-time decoder consumes. All share `start()`/`stop()`/`read(n)`/`read_chunk()` (typed `StreamChunk`)/`sfreq`/`n_channels`/`channel_names`/`dropped_samples`, buffered by the shared `RingBuffer` from `universal-brain-contract`.

### Install (all wheels are release assets)

```sh
gh release download latest -R hieudoanm/universal.brain.extensions -p 'universal_brain_{contract,adapter_*}-*.whl' -D wheels

uv venv && source .venv/bin/activate
uv pip install \
  wheels/universal_brain_contract-*.whl \
  wheels/universal_brain_adapter_brainflow-*.whl \
  wheels/universal_brain_adapter_openbci-*.whl \
  wheels/universal_brain_adapter_lsl-*.whl
```

Install `contract` first — every adapter depends on it. Then `brainflow` before `openbci` — it is a dependency, also on this release. Vendor SDKs (`brainflow`, `pylsl`) are pulled in as package deps; `pylsl` may need `brew install liblsl` on macOS.

### `universal_brain_lsl` — any LSL stream

Works with anything that speaks [Lab Streaming Layer](https://github.com/sccn/labstreaminglayer): OpenBCI GUI, BrainFlow LSL output, FieldTrip, Muse, Neuracle, recorded playback.

```python
from universal_brain_lsl import LslSource

src = LslSource(stream_name="OpenBCI_GUI", stream_type="EEG")
src.start()
window = src.read(250)   # newest 250 samples/channel (1 s @ 250 Hz), or None
```

### `universal_brain_brainflow` — any BrainFlow board

Streams any [BrainFlow](https://brainflow.org)-supported board (OpenBCI, Muse, Emotiv, Interaxon…). Board support/firmware is BrainFlow's job.

```python
from universal_brain_brainflow import BrainflowSource
from brainflow.board_shim import BoardIds

src = BrainflowSource(BoardIds.CYTON_BOARD, serial_port="/dev/tty.usbserial*")
src.start()
window = src.read(250)
```

### `universal_brain_openbci` — OpenBCI presets + `ubci-list`

Named presets over the BrainFlow adapter — `cyton`, `cyton_daisy`, `ganglion`, WiFi variants. Ships a `ubci-list` console script that prints supported board names.

```python
from universal_brain_openbci import OpenBCISource

src = OpenBCISource("cyton_daisy")   # 16 channels over Daisy
src.start()
window = src.read(250)
```

```bash
ubci-list   # supported board names → BrainFlow board ids
```

Docs: [Adapters overview](https://hieudoanm.github.io/universal.brain.extensions/docs/adapters/) · [LSL](https://hieudoanm.github.io/universal.brain.extensions/docs/adapters/lsl/) · [BrainFlow](https://hieudoanm.github.io/universal.brain.extensions/docs/adapters/brainflow/) · [OpenBCI](https://hieudoanm.github.io/universal.brain.extensions/docs/adapters/openbci/).

---

## Studio — desktop app

Local-first workstation for the whole workflow: import recordings (MNE/NIfTI/CIFTI), browse the model catalogue and download checkpoints, run embedding inference, explore embeddings (PCA/UMAP/t-SNE, 3D sensor + cortical views), train leakage-safe experiments, run NeuralBench benchmarks and export publication-ready reports. macOS, Windows and Linux, x86_64 and ARM.

### Install

```sh
# downloads the platform installer — no checkout needed
curl -fsSL https://raw.githubusercontent.com/hieudoanm/universal.brain.extensions/master/scripts/install.sh | bash
```

Or grab a bundle directly from this release's assets:

| Platform            | Assets                                                    |
| ------------------- | --------------------------------------------------------- |
| macOS Apple Silicon | `ubx-macos-aarch64.dmg`, `ubx-macos-aarch64.app.zip`      |
| macOS Intel         | `ubx-macos-x86_64.dmg`, `ubx-macos-x86_64.app.zip`        |
| Windows x86_64/ARM  | `ubx-windows-{x86_64,aarch64}-setup.exe`, matching `.msi` |
| Linux x86_64/ARM    | `ubx-linux-{x86_64,aarch64}.deb`, `.rpm`, `.AppImage`     |

The installer puts the app in place (`/Applications` on macOS, `dpkg`/installer on Linux/Windows); the AppImage and `.app.zip` are self-contained. First launch spawns the bundled Python engine automatically — the status bar shows worker health.

### From source

```sh
git clone https://github.com/hieudoanm/universal.brain.extensions
cd universal.brain.extensions
./scripts/setup.sh          # pnpm install + uv sync
./scripts/install-local.sh  # release build, then install the bundle
```

Requires Node 26, pnpm 12, Rust stable, `uv` and the Tauri system deps. `./scripts/install-local.sh` accepts `--skip-build` to reuse an existing bundle.

---

## Python wheels — all packages

Every uv package ships a `py3-none-any` wheel **and** an sdist on this release. One-shot download:

```sh
gh release download latest -R hieudoanm/universal.brain.extensions -p '*.whl' -D wheels
```

| Wheel                                     | Provides                                       |
| ----------------------------------------- | ---------------------------------------------- |
| `universal_brain_contract-*.whl`          | `universal_brain_contract` — shared data types |
| `universal_brain_engine-*.whl`            | `universal_brain_engine` — backend + worker    |
| `universal_brain_flow-*.whl`              | `universal_brain_flow` SDK + `ubflow` CLI      |
| `universal_brain_adapter_lsl-*.whl`       | `universal_brain_lsl`                          |
| `universal_brain_adapter_brainflow-*.whl` | `universal_brain_brainflow`                    |
| `universal_brain_adapter_openbci-*.whl`   | `universal_brain_openbci` + `ubci-list`        |

Install order: `contract` first (engine and every adapter depend on it), then `engine` → `flow`; among adapters `brainflow` → `openbci`. The same wheels are reachable without `gh` at `https://github.com/hieudoanm/universal.brain.extensions/releases/latest/download/<asset-name>` — filenames are versioned, so resolve them from this release's asset list.

Requires **Python 3.15.2 exactly** — every package pins `requires-python = "==3.15.2"` and `.python-version`; `uv` resolves the interpreter automatically.

---

## Repository layout

- `packages/desktop` — Studio, the Tauri app (`@ubx/desktop`): React frontend in `src/`, Rust shell in `src-tauri/`
- `packages/engine` — Engine, the Python scientific backend (`universal_brain_engine`), managed by uv
- `packages/pipeline` — Pipeline (`universal_brain_flow`): scientific SDK + `ubflow` CLI over the engine
- `packages/adapters` — live EEG acquisition adapters (`universal_brain_{lsl,openbci,brainflow}`)
- `packages/landing` — Next.js static site: downloads page + `docs/` rendered as browsable documentation
- `docs/` — product spec, architecture, API and testing strategy
- `scripts/` — `setup.sh`, `check.sh` (all local gates), `install.sh` (release installer, curl-friendly), `install-local.sh` (build + install)

See `AGENTS.md` for contributor conventions and `packages/landing/AGENTS.md` for the site.
