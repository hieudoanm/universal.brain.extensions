---
title: 'Universal Brain Extensions: an extensible neuroscience analysis platform'
description:
  'How Universal Brain Extensions supports Meta’s Universal Brain Model
  announcement — a reproducible scientific pipeline (Python SDK + CLI) at the
  core, and a local-first desktop Studio as the way researchers interact with
  it.'
date: '2026-02-09'
tags: [release, pipeline, studio]
order: 1
data_provenance: none
model_execution: none
scientific_status: demonstration
dataset_name: 'Synthetic — generated inside the notebook'
dataset_source: 'n/a'
dataset_licence: 'n/a'
author: 'Hieu Doan'
category: 'platform'
featured: 'true'
relatedArticles:
  [
    eeg-sleep-staging-study,
    meg-typing-decoding-study,
    live-eeg-streaming-study,
    eeg-first-embedding-study,
    inside-universal-brain-study,
  ]
---

# Universal Brain Extensions: an extensible neuroscience analysis platform

Meta’s [Universal Brain Model announcement](https://aidemos.atmeta.com/universal-brain/blog/) introduced a single encoder trained on **113,000 hours** of EEG, MEG, intracranial, fMRI and fNIRS recordings — ranking first on every device of the 74-task **NeuralBench** benchmark released alongside it.

The model and its code are open. What the announcement does not ship is the reproducible workflow around it: validating recordings, preprocessing them, running the encoder at scale, probing embeddings, training downstream decoders, benchmarking against NeuralBench and writing up results. **Universal Brain Extensions** is our open-source answer — and deliberately not "a GUI for one model". It is an extensible neuroscience analysis platform with room to grow beyond Universal Brain to other foundation models, methods and modalities.

## The problem

A real neuroscience workflow touches many tools: recordings arrive in different formats, preprocessing lives in ad-hoc scripts, foundation models in notebooks, statistics in spreadsheets, figures in yet another app. Every hand-off loses provenance — which filter, which checkpoint, which split produced this number?

Universal Brain Extensions brings those steps into one reproducible, extensible environment.

## The pipeline — the scientific core

`universal-brain-flow` (`packages/pipeline`) is the platform's scientific pipeline: a Python SDK and `ubflow` CLI that run composable stages over the shared engine:

```text
validate → preprocess → features/embed → pca/umap/tsne → experiment
```

- **Import and validate** neural data (MNE formats, NIfTI, CIFTI)
- **Preprocess** recordings (filter, resample, crop, interpolate bads)
- **Run foundation models** — Universal Brain XTiny through Base, or classical bandpower features
- **Extract neural representations** — token embeddings, mean-pooled windows, dimensionality reduction
- **Evaluate and compare** experiments — leakage-safe block/group/random splits, cross-validation, metrics, persisted provenance records
- **Export** reproducible results as JSON, Markdown, HTML, PDF or CSV

The pipeline runs **independently** — from a notebook, a shell script or CI — without opening the desktop application. Every stage maps to an engine function, so nothing is duplicated; custom stages can be registered for new algorithms.

## Studio — the interactive face

Studio (`packages/desktop`) makes those capabilities accessible through a graphical environment: a Tauri 2 + React desktop app where researchers can explore datasets and recordings, configure and execute pipelines, inspect neural signals and embeddings, explore 3D brain visualisations, compare models and experiments, and generate research reports.

The key point: **Studio does not implement a separate scientific workflow. It provides a visual interface to the same pipeline and engine.**

## How they fit together

```text
universal-brain-flow          universal_brain_engine
Scientific Pipeline      →    Shared Scientific Foundation
Python SDK · CLI · exec       UB · MNE · sklearn · NeuralBench
        ↑                            ↑
        └──────── Studio ────────────┘
             Explore · Configure · Visualise

packages/adapters — live EEG acquisition (LSL · OpenBCI · BrainFlow)
feeds the same (channels, samples) windows into the pipeline.
```

- **Pipeline** (`packages/pipeline`) — the reproducible science, headless
- **Studio** (`packages/desktop`) — the interactive workbench
- **Adapters** (`packages/adapters`) — live EEG acquisition (LSL, OpenBCI, BrainFlow) into `(channels, samples)` windows for real-time and BCI work
- **Engine** (`packages/engine`) — `universal_brain_engine`, the shared scientific backend

Everything is local-first: recordings and embeddings never leave your machine; only model weights download, from Hugging Face.

The [study posts](/universal.brain.extensions/blog/) in this blog walk through what that looks like on real public datasets — sleep staging on EEG, seizure detection on iEEG, motor imagery on fNIRS, task decoding on fMRI and sentence decoding on MEG.

Get started with the [documentation](/universal.brain.extensions/docs/) or the [downloads](/universal.brain.extensions/downloads/) page.
