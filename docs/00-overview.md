# 00 — Overview

## Vision

This repository provides open-source extensions for Meta's Universal Brain
Model. Its flagship, **Universal Brain Studio**, is a desktop workbench for
neuroscience research: a single app that manages recording datasets, explores
brain data, runs models and experiments, analyses results and produces
reports. The same engine is also exposed headlessly through the Pipeline
extension (`packages/pipeline`).

It is built directly on Meta's **Universal Brain Model** — the open
foundation model for brain activity introduced in the
[announcement](https://aidemos.atmeta.com/universal-brain/blog/), with
[code](https://github.com/facebookresearch/universal-brain) and
[weights](https://huggingface.co/facebook/universal-brain-base) released
publicly. The model reads EEG, MEG, intracranial, fMRI and fNIRS
recordings through a single encoder, was trained on 113,000 hours of
recordings from 526 studies, and ranks first on every device of
NeuralBench — the 74-task benchmark released alongside it.

Alongside Studio and Pipeline, `packages/adapters` provides live EEG
acquisition (LSL, OpenBCI, BrainFlow) as `(channels, samples)` ring-buffer
sources for real-time and interactive work.

Studio is the local-first desktop environment that makes that model
usable in a real research workflow: import a recording, run the encoder,
inspect the embeddings in 3D, train downstream experiments, benchmark
against NeuralBench and export publication-ready reports — all without
data leaving the machine.

## Scope

- **In scope**: local-first desktop app; project/workspace management;
  neuroscience recording import and inspection (MNE-readable formats);
  Python scientific engine (torch, MNE, nibabel, nilearn, scikit-learn);
  job tracking with progress; system monitoring.
- **Out of scope**: cloud sync, accounts, collaboration, web deployment.

## Architecture in one paragraph

A React + TypeScript frontend in a Tauri 2 shell talks to a Rust core,
which spawns a long-lived Python worker (`universal_brain_engine.worker`) over a
JSON-RPC stdio protocol. Heavy scientific work happens in the engine;
the shell stays responsive and renders state from zustand stores.
