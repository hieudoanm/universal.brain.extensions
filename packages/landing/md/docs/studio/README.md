---
title: 'Studio'
description: 'Universal Brain Studio — the desktop workstation: workspaces, what each one does, and the engine methods behind them.'
order: 15
---

# Studio

**Universal Brain Studio** (`packages/desktop`) is the desktop face of the platform: a Tauri 2 shell hosting a React/TypeScript frontend that drives `universal_brain_engine` over a stdio JSONL worker. Everything is local — no cloud, no accounts, no telemetry.

The sidebar has seven workspaces. Each is a view over the same project directory; long-running work (downloads, inference, experiments, benchmarks) reports progress as engine events, and the status bar shows worker health plus system stats.

## Overview

The landing workspace: worker status, Python/package versions, uptime, and system resources (CPU, memory, disk). Use it to confirm the engine spawned correctly before doing anything else — `starting → ready` is the healthy path.

## Data Explorer

Where recordings live. Lists every recording in the project (`datasets.list_recordings`) and, for the selected file:

- **Import** — copy an MNE-readable file (`.fif`, `.edf`, `.bdf`, `.set`, `.vhdr`…) into the project (`datasets.import_file`).
- **Validate** — structural checks: channels, sampling rate, units, duration (`datasets.validate`).
- **Inspect** — full metadata: channel names/types/positions, annotations/events (`datasets.inspect`).
- **Preview** — a downsampled trace rendered as a chart (`datasets.preview`, `.npy` payload decoded client-side).

## Brain Explorer

A 3D view of the recording's sensor layout and cortex (`brain.sensors`, `brain.surfaces`). Layer toggles show/hide sensor points, cortical surfaces (inflated pial/white surfaces), and a head outline; the legend maps point colors to channel kinds (MEG, EEG, STIM, EOG…) and flags bad channels in red. Requires a project recording — pick one in Data Explorer first.

## Model Laboratory

The Universal Brain model hub:

- **Catalogue / status** — available model sizes and their download state (`models.catalogue`, `models.status`).
- **Download** — fetch weights; progress streams as `models.download.progress` events.
- **Inference** — score windows of a recording (`models.inference`): choose the recording, model size, compute device, window start/duration, and a cap on windows. Progress arrives as `models.inference.progress` events; embeddings land in the project's `embeddings/` area for the next workspaces.

## Experiment Studio

Train and compare decoders on stored embeddings (`experiments.*`). The form exposes the full `experiments.run` surface: embedding source, decoder (`logistic_regression` by default), split strategy (`block` default — avoids leakage on autocorrelated data), label source (`events` or an explicit label file/`.npy`), event-policy for mapping events onto windows, optional group ids and CV folds. Results list under `experiments.list`; pick two runs to diff their metrics with `experiments.compare`. The **NeuralBench** section runs the built-in benchmark suites (`benchmarks.info`, `benchmarks.run`, `benchmarks.list`) across device × task × model combinations — long runs can be cancelled with `jobs.cancel`.

## Visual Analytics

Exploratory views over an embedding `.npy` file (`embeddings.list` to pick one): 2-D/3-D projections via PCA, UMAP and t-SNE (`analytics.pca`, `analytics.umap`, `analytics.tsne`), K-Means cluster labels (`analytics.cluster`), and bandpower features over time (`analytics.bandpower`). All are one engine call each — parameters match the [API reference](../api-reference/engine-methods.md).

## Research Reports

Exports. Lists report files already in the project (`reports.list`) and writes a new markdown/HTML report from any run record — experiment or benchmark (`reports.export`).

## Where the data lives

Every workspace reads and writes inside the project directory the shell created: recordings under the datasets area, weights under the engine's cache, embeddings and `experiment.json` run records under `embeddings/`/`experiments/`, reports under `reports/`. Deleting a project folder deletes everything — there is no hidden database.

See [Workflows](workflows.md) for an end-to-end example, and [Architecture](../concepts/architecture.md) for how the shell, frontend and engine fit together.
