---
title: 'From a real EEG recording to your first neural embedding'
description:
  'The shortest honest path from an EDF file on disk to a matrix of Universal
  Brain embeddings: inspect, window, infer — with real outputs and provenance
  at every step.'
date: '2026-12-10'
author: 'Hieu Doan'
category: 'methods'
tags: [eeg, tutorial, embeddings, reproducibility]
order: 8
data_provenance: real
acquisition: file-based
model_execution: actual
scientific_status: demonstration
dataset_name: 'EEG Motor Movement/Imagery Dataset (EEGMMIDB)'
dataset_source: 'https://physionet.org/content/eegmmidb/'
dataset_licence: 'ODC-By 1.0'
notebook: 'methods/eeg-first-embedding.ipynb'
relatedArticles:
  [
    live-eeg-streaming-study,
    eeg-sleep-staging-study,
    universal-brain-extensions,
    inside-universal-brain-study,
    temporal-representations-study,
    eeg-decoding-bci-study,
    embedding-vs-traditional-benchmark-study,
  ]
---

# From a real EEG recording to your first neural embedding

> **EEG** — electric fields recorded at the scalp. The most common neuroimaging modality, and the one the Universal Brain Model was primarily trained on.

## Abstract

We load a real 64-channel EEG recording (PhysioNet EEG Motor Movement/Imagery, ODC-By 1.0), inspect it, slice it into model-sized windows, and run each window through the Universal Brain `xtiny` checkpoint. Every window yields a pooled embedding vector; we visualise the embedding trajectory over time and verify that the pipeline reports honest provenance — sampling rate, window duration, channel count, segment identity and per-stage latency — rather than silently coercing the data into shape.

## Introduction

Foundation models for neural data promise a single encoder that turns any supported recording into a reusable representation. Before trusting such a model on a research question, it is worth seeing exactly what happens between "file on disk" and "embedding vector": which preprocessing runs, what the input tensor looks like, what comes out, and how long it takes.

This post does that on a real recording — no synthetic data — and keeps every intermediate inspectable. The same `stream.infer_chunk` call used here is what the streaming pipeline calls on live data.

## Methods

### Data

We use run S001R01 from the PhysioNet EEG Motor Movement/Imagery Database (Goldberger et al., 2000): 64 scalp EEG channels at 160 Hz, recorded while the subject performed real and imagined fist/foot movements. The dataset is distributed under ODC-By 1.0. The notebook downloads a single EDF file (~25 MB) into a gitignored `work/` directory.

### Model and pipeline

- **Model**: Universal Brain `xtiny` checkpoint (smallest released size), loaded via `universal_brain.load_processor` / `load_encoder` inside `universal_brain_engine.models.stream.infer_chunk`.
- **Windowing**: `StreamWindower` with 8 s windows at 50 % overlap — the model's native EEG context length.
- **Output**: per-window token embeddings plus a mean-pooled vector (the "pooled" embedding).

No labels are used anywhere in this tutorial; the point is the encoding path itself.

## Results

The recording loaded as **64 EEG channels at 160 Hz, 61.0 s** (measured 2009-08-12). A quick look at the raw trace:

![First 10 s of S001R01 — four EEG channels](/images/blog/eeg-first-embedding-study-fig1.png)

and the spectrum across the recording:

![Welch PSD, 1–45 Hz, averaged over channels](/images/blog/eeg-first-embedding-study-fig2.png)

From the full 60.99 s crop the windower emitted **14 overlapping 8 s windows** (1280 samples each), all in `stream_segment 0`, `stream_epoch 0`, `timing_clean=True`. Every window ran through the real UB `xtiny` processor + encoder:

- Token embeddings: `(1, 1024, 128)` per window — 1024 tokens of 128 dimensions.
- Pooled embedding: `(128,)` per window → matrix `E` of shape **(14, 128)**, `float32`, all finite, 14/14 unique rows.
- Latency (mean per window): raw build 3 ms, **processor 652 ms**, **encoder 673 ms**, total **1328 ms** — about 19 s for the full minute of EEG on CPU.

Projecting the pooled embeddings onto their first two principal components, coloured by window time:

![PCA of the 14 pooled embeddings, coloured by window mid-time](/images/blog/eeg-first-embedding-study-fig3.png)

One honest wrinkle surfaced in the logs: the processor's 0.1 Hz high-pass needs a ~33 s FIR filter, longer than any 8 s window, so `neuralset` drops just that filter for short windows (`on_filter_too_long="drop"`, set by `infer_chunk`). The notch filter and the rest of the chain still run — this is visible in the notebook output rather than hidden.

## Discussion

Three things are worth noticing in the outputs. First, the pooled embedding is a single fixed-width vector (128-d for `xtiny`) regardless of how many channels or how long the recording is — the processor maps any supported montage onto the model's token grid. Second, every window carries provenance (`stream_segment`, `stream_epoch`, `segment_reason`, `timing_clean`, `seq_min`/`seq_max`) so a downstream analysis can always ask _which part of the recording_ produced a given embedding. Third, inference is fast enough for interactive use on CPU — ~1.3 s per 8 s window, roughly 6× real time — but the cost is split roughly evenly between the UB processor's filtering and the encoder itself.

The PCA plot is deliberately unexciting: with no labels and a single recording, neighbouring windows in time cluster because brain state drifts slowly. That is what an embedding space is supposed to show — structure a downstream classifier or connectivity analysis can exploit. The [sleep-staging study](/blog/eeg-sleep-staging-study/) shows the same path with a classifier on top, and the [live-streaming post](/blog/live-eeg-streaming-study/) shows it running on a simulated acquisition.

> **Preprocessing caveat (audit M4).** The UB EEG extractor applies a 0.1–75 Hz FIR bandpass plus 50/60 Hz notch. The 0.1 Hz highpass FIR needs ~33 s of contiguous signal — **every windowed inference here (<33 s) runs with the highpass dropped** (`on_filter_too_long="drop"`), and windows under ~7 s additionally distort the notch FIR. Windowed embeddings therefore differ from file-mode inference, which sees ≥33 s segments. Treat windowed results as the streaming code path, not identical to file inference.

## Limitations

- **`xtiny` is the smallest checkpoint** — larger sizes (`tiny`, `small`, …) produce richer embeddings at higher latency; this tutorial optimises for reproducibility, not accuracy.
- **No labels were used** — this is an encoding walkthrough, not a decoding study.
- **Unit handling is minimal** — EDF physical units are not normalised to volts here; the UB processor applies its own scaling, but montages with unusual units deserve a check.
- **Model weights are CC BY-NC 4.0** — the upstream Universal Brain checkpoints are non-commercial; UBX itself is Apache-2.0. Verify the current upstream licence before any commercial use.

## Conclusion

A real EEG file becomes a matrix of neural embeddings through three inspectable steps: `StreamChunk` (data + timing + provenance), `StreamWindower` (model-sized windows), and `infer_chunk` (processor + encoder + latency report). Nothing in that path is a black box — and the same functions serve both file-based studies and live acquisition.

## Code and data availability

- Recording: S001R01.edf from the PhysioNet EEG Motor Movement/Imagery Database (ODC-By 1.0) — downloaded by the notebook into `notebooks/blog/work/` (gitignored).
- Code: `universal_brain_engine.models.stream` (`StreamWindower`, `infer_chunk`), `universal_brain_contract.StreamChunk` — Apache-2.0.
- Model: Universal Brain `xtiny` via `universal_brain` (weights CC BY-NC 4.0 — see Limitations).

> **Runnable notebook.** `packages/landing/notebooks/blog/methods/eeg-first-embedding.ipynb` — requires the `universal-brain-flow` kernel (`uv sync` in `packages/pipeline`, then `python -m ipykernel install --user --name universal-brain-flow`).
