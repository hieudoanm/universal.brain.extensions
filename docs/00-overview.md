# 00 — Overview

## Vision

This repository provides open-source extensions for Meta's Universal Brain Model. Its flagship, **Universal Brain Studio**, is a desktop workbench for neuroscience research: a single app that manages recording datasets, explores brain data, runs models and experiments, analyses results and produces reports. The same engine is also exposed headlessly through the Pipeline extension (`packages/pipeline`).

It is built directly on Meta's **Universal Brain Model** — the open foundation model for brain activity introduced in the [announcement](https://aidemos.atmeta.com/universal-brain/blog/), with [code](https://github.com/facebookresearch/universal-brain) and [weights](https://huggingface.co/facebook/universal-brain-base) released publicly. The model reads EEG, MEG, intracranial, fMRI and fNIRS recordings through a single encoder, was trained on 113,000 hours of recordings from 526 studies, and ranks first on every device of NeuralBench — the 74-task benchmark released alongside it.

Alongside Studio and Pipeline, `packages/adapters` provides live EEG acquisition (LSL, OpenBCI, BrainFlow) as `(channels, samples)` ring-buffer sources for real-time and interactive work.

Studio is the local-first desktop environment that makes that model usable in a real research workflow: import a recording, run the encoder, inspect the embeddings in 3D, train downstream experiments, benchmark against NeuralBench and export publication-ready reports — all without data leaving the machine.

## Scope

- **In scope**: the whole monorepo —
  - `packages/desktop` — Studio, the local-first desktop workbench (Tauri 2 + React + Rust);
  - `packages/engine` — `universal_brain_engine`, the Python scientific backend (torch, MNE, nibabel, nilearn, scikit-learn, neuralbench) exposed as a stdio JSONL worker;
  - `packages/pipeline` — `universal_brain_flow` SDK + `ubflow` CLI for headless, reproducible pipelines;
  - `packages/contract` — `universal_brain_contract`, the shared neural-data types (`StreamChunk`/`Event`/`RingBuffer`) engine and adapters depend on;
  - `packages/adapters` — live EEG acquisition sources (LSL, OpenBCI, BrainFlow) as `(channels, samples)` ring buffers;
  - `packages/landing` — Next.js static site: downloads, browsable docs (`md/docs/`) and blog/study posts (`md/blog/` + `notebooks/blog/`).
- **Out of scope**: cloud sync, accounts, collaboration, web deployment of the app itself (the landing site is static marketing/docs only).

## Architecture in one paragraph

Studio: a React + TypeScript frontend in a Tauri 2 shell talks to a Rust core, which spawns a long-lived Python worker (`universal_brain_engine.worker`) over a JSON-RPC stdio protocol. Heavy scientific work happens in the engine; the shell stays responsive and renders state from zustand stores. Pipeline calls the same engine functions in-process (no worker); Adapters are standalone `uv` projects producing ring-buffer windows for future real-time decoding.
