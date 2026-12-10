# Universal Brain Extensions

Neuroscience research runs on fragmented tooling: recordings in one app,
preprocessing in scripts, foundation models in notebooks, analysis in
spreadsheets, write-ups somewhere else. **Universal Brain Extensions** is
an extensible, open-source platform that brings the whole workflow —
import, validate, preprocess, model inference, analysis, evaluation,
reporting — into one reproducible environment built on Meta's
[Universal Brain Model](https://aidemos.atmeta.com/universal-brain/blog/)
(the open foundation model for EEG, MEG, iEEG, fMRI and fNIRS — 113k hours
of recordings, via `facebookresearch/universal-brain` and
`facebook/universal-brain-*` checkpoints on Hugging Face).

## The pipeline — the scientific core

`universal-brain-flow` (`packages/pipeline`) is the platform's scientific
pipeline: a Python SDK and `ubflow` CLI that run composable stages —
`validate → preprocess → features/embed → pca/umap/tsne → experiment` —
over the shared engine. It runs standalone and headless, from a notebook,
a script or CI, without the desktop app; every run writes a reproducible
experiment record that can be listed, inspected, compared and exported.

## Studio — the interactive face

Studio (`packages/desktop`) puts the same pipeline behind a graphical
workbench: explore recordings and their validation, configure and run
experiments, inspect signals, embeddings and 3D brain anatomy, compare
models and results, and export publication-ready reports. It does not
implement a separate scientific workflow — it is a visual interface to
the pipeline and engine.

## Adapters — live acquisition

`packages/adapters` provides live EEG acquisition for real-time and
interactive work: `universal_brain_lsl` (any Lab Streaming Layer stream),
`universal_brain_openbci` (Cyton/Ganglion presets) and
`universal_brain_brainflow` (any BrainFlow board). All expose the same
`Source` interface — `start()`/`stop()`/`read(n)` returning
`(channels, samples)` windows — the input the pipeline and future BCI
decoder consume.

## Shared foundation

`universal_brain_engine` (`packages/engine`) is the scientific engine
underneath both: MNE/NIfTI/CIFTI readers, the Universal Brain model
adapter, sklearn decoders and the NeuralBench runner, exposed to Studio
as a supervised stdio JSONL worker.

See `packages/desktop/PROMPT.md` for the Studio product spec and
`docs/04-architecture.md` for the design.

## Layout

- `packages/desktop` — Studio: Tauri app (React + TS frontend in `src/`, Rust shell in `src-tauri/`)
- `packages/engine` — Engine: Python scientific backend (`universal_brain_engine`, managed by uv)
- `packages/pipeline` — Pipeline: `universal_brain_flow` SDK + `ubflow` CLI over the engine
- `packages/adapters` — acquisition adapters: `universal_brain_{lsl,openbci,brainflow}` live EEG sources
- `packages/landing` — Next.js static site (downloads + docs)
- `docs/` — product spec (numbered 00–12)
- `scripts/` — `setup.sh`, `check.sh`, `install.sh`, `install-local.sh`, `app-screenshot.sh`

## Develop

```sh
pnpm install          # frontend deps
pnpm dev              # vite only
pnpm tauri dev        # full desktop app (builds Rust + spawns engine)
```

Engine only:

```sh
cd packages/engine
uv run pytest         # tests
uv run python -m universal_brain_engine.worker   # stdio JSONL worker
```

## Packaging

```sh
pnpm tauri build   # → src-tauri/target/release/bundle/
```

The engine source (`packages/engine/pyproject.toml` + `src/`) ships inside the
bundle as a resource. The packaged app still resolves Python through `uv`
(falling back to `python3` + `PYTHONPATH`); on first launch `uv run` creates
the environment and installs the scientific stack (~2 GB). Model weights and
datasets download on demand from Hugging Face / their sources.

shortcut: no embedded Python runtime — requires `uv` (or python3+deps) on the
host. Upgrade path: bundle a standalone CPython via PyInstaller/briefcase when
distribution to non-dev machines matters.

## Python packages

`packages/engine`, `packages/pipeline` and `packages/adapters/*` are uv
projects that build standard wheels/sdists, published on the rolling
`latest` GitHub release alongside the desktop bundles
(`.github/workflows/ci-release.yaml`); sibling path-deps aren't on an
index, so install in dependency order —
engine → flow, brainflow-adapter → openbci-adapter — e.g.
`uv pip install engine-0.1.0-*.whl flow-0.1.0-*.whl`.

## Engine protocol

The Rust shell spawns `uv run --project packages/engine python -m
universal_brain_engine.worker` and speaks newline-delimited JSON:

- request `{"id": N, "method": "health", "params": {}}`
- response `{"id": N, "result": …}` or `{"id": N, "error": "…"}`
- event `{"event": {"type": "…", "data": …}}` → forwarded to the webview as
  the `engine-event` Tauri event.
