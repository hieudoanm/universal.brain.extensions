# Universal Brain Extensions documentation

**Universal Brain Extensions** is an extensible, open-source neuroscience analysis platform built on Meta's Universal Brain Model — a reproducible scientific pipeline at its core, live acquisition adapters, and a desktop Studio as the interactive face:

- **Pipeline** (`packages/pipeline`) — `universal_brain_flow`, a Python SDK and `ubflow` CLI for multi-stage neuroscience pipelines over the shared engine. Runs headless from notebooks, scripts or CI.
- **Adapters** (`packages/adapters`) — live EEG acquisition (LSL, OpenBCI, BrainFlow) into `(channels, samples)` windows for real-time and BCI work.
- **Studio** (`packages/desktop`) — a cross-platform desktop research workstation: a Tauri 2 shell (Rust) hosting a React/TypeScript frontend, driving the same engine (`universal_brain_engine`) as a stdio JSONL worker. A visual interface to the pipeline — not a separate workflow.

> This tree is the user-facing documentation rendered at `/docs`. The repo-root `docs/` directory holds the internal product/architecture spec — normative for implementation, not rendered here.

## Sections

- **Getting started** — install the app and run your first project.
- **Pipelines** — the `universal-brain-flow` SDK and `ubflow` CLI: the scientific core of the platform.
- **Adapters** — live EEG acquisition (LSL, OpenBCI, BrainFlow) into `(channels, samples)` windows.
- **Concepts** — how the shell, frontend and engine fit together.
- **Guides** — development setup, the engine protocol, troubleshooting.
- **API reference** — every engine method the worker exposes.
- **Studio** — the desktop workstation: workspaces, workflows, what each view does.

## Packages

| Package             | Purpose                                                                                |
| ------------------- | -------------------------------------------------------------------------------------- |
| `packages/engine`   | `universal_brain_engine` — Python scientific backend, managed by `uv`                  |
| `packages/pipeline` | `universal_brain_flow` — scientific SDK + `ubflow` CLI over the engine                 |
| `packages/contract` | `universal_brain_contract` — shared `StreamChunk`/`Event`/`RingBuffer` types           |
| `packages/adapters` | `universal_brain_{lsl,openbci,brainflow}` — live acquisition adapters                  |
| `packages/desktop`  | `@ubx/desktop` — Tauri app (React frontend in `src/`, Rust in `src-tauri/`)            |
| `packages/landing`  | `@ubx/landing` — Next.js static site; this docs tree is rendered by its `/docs` routes |

## Getting started

- [Installation](getting-started/installation.md)
- [Quickstart](getting-started/quickstart.md)

## Pipelines

- [Pipelines overview](pipeline/README.md)
- [SDK reference](pipeline/sdk.md)
- [CLI reference](pipeline/cli.md)

## Adapters

- [Adapters overview](adapters/README.md)
- [LSL adapter](adapters/lsl.md)
- [OpenBCI adapter](adapters/openbci.md)
- [BrainFlow adapter](adapters/brainflow.md)

## Concepts

- [Architecture](concepts/architecture.md)
- [Streaming reliability](concepts/streaming.md)
- [Experiments and validation](concepts/experiments.md)

## Guides

- [Importing recordings](guides/recordings.md)
- [Development setup](guides/development.md)
- [Engine protocol](guides/engine-protocol.md)
- [Troubleshooting](guides/troubleshooting.md)

## API reference

- [Engine methods](api-reference/engine-methods.md)

## Studio

- [Studio overview](studio/README.md)
- [Workflows](studio/workflows.md)
