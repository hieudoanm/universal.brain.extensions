---
title: 'Workflows'
description: 'End-to-end Studio walkthrough — from a raw recording to a trained decoder, an analytics view and an exported report.'
order: 16
---

# Workflows

A complete pass through Studio, start to finish. Every step names the workspace and the engine method it drives — the same calls are available headless via the [engine protocol](../guides/engine-protocol.md) or scripted through [`ubflow`](../pipeline/cli.md).

## 1. Create a project

Launch the app (`pnpm tauri dev` or an installed bundle). On first run, create a project: a name plus a root folder. Studio makes the directory layout; the Overview workspace should show worker health `ready`.

## 2. Import and inspect a recording

In **Data Explorer**, import a recording — an overnight EEG `.edf`, a BIDS-iEEG export, an fMRI CIFTI file, anything MNE reads. Then:

- **Validate** to catch structural problems early (bad channel counts, missing units).
- **Inspect** to review channels, sampling rate, duration and annotations.
- **Preview** to eyeball the trace before spending compute.

If the file is problematic, **preprocess** it first — `datasets.preprocess` (lowpass/highpass/resample/interpolate bads) writes a clean `.fif` you can re-import.

## 3. Check the sensor layout

Open **Brain Explorer** with the recording selected. Confirm the sensor cloud sits on the head, bad channels show red, and cortical surfaces load if you want anatomical context. This catches montage/coordinate problems before inference.

## 4. Download a model and run inference

In **Model Laboratory**, pick a size from the catalogue and download it (progress streams live). Then run inference on the recording: choose the model, device (`cpu`/`cuda`), and window parameters (`duration`, `max_windows`). Each window produces an embedding saved under the project's `embeddings/` area.

## 5. Train a decoder

In **Experiment Studio**, run an experiment on the new embedding file:

- **Split** — `block` for continuous recordings (prevents leakage), `random` only when windows are independent.
- **Labels** — `events` to derive them from annotations, or point at an explicit label file.
- **Event policy** — how events map onto windows (`majority_overlap` default; `onset`, `overlap`, `nearest` for other paradigms).
- Optional **CV folds** and **embargo** for stricter evaluation.

The run record lands in `experiments/` as `experiment.json`. Run a second configuration, then select both runs and **compare** to see the metric diff.

## 6. Explore the embedding space

In **Visual Analytics**, pick the embedding `.npy` and project it — UMAP for cluster structure, PCA for a linear view, t-SNE for local neighbourhoods. Add K-Means labels to see whether classes separate, or compute **bandpower** features if your question is spectral rather than geometric.

## 7. Export a report

In **Research Reports**, export the experiment (or benchmark) record to markdown/HTML. The report bundles the run's parameters, metrics and provenance — enough to reproduce or attach to a write-up.

## 8. Benchmark across hardware (optional)

The NeuralBench section of **Experiment Studio** sweeps device × task × model combinations (`benchmarks.run`) and stores each run for `benchmarks.list`. Use it to answer "which size/device fits my data" before committing to a decoder config.

## Same work, headless

Every step above is one method call. The pipeline SDK wraps the common sequence:

```python
from universal_brain_flow import Dataset, Pipeline

ds = Dataset.open("recording.edf")          # validate + inspect
ds.download_model("base")                   # models.download
ds.run_inference(device="cpu")              # models.inference → embeddings
pipe = Pipeline("my-study")
pipe.add_stage({"name": "umap"})            # analytics.umap
pipe.add_stage({"name": "cluster", "params": {"n_clusters": 4}})
result = pipe.run()                         # writes experiment.json
```

See the [SDK reference](../pipeline/sdk.md) for stage params and the [CLI reference](../pipeline/cli.md) for the `ubflow` equivalent of each step.
