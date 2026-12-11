---
title: 'One foundation model, five neural recording modalities'
description:
  'What "one model for EEG, MEG, iEEG, fMRI and fNIRS" actually requires of each
  signal — verified processor configs, token geometry and the UBX capability
  matrix, introspected live rather than copied from a spec sheet.'
date: '2026-12-10'
author: 'Hieu Doan'
category: 'methods'
tags: [modalities, architecture, reproducibility]
order: 10
data_provenance: synthetic
acquisition: simulated
model_execution: actual
scientific_status: methodological
dataset_name: 'Synthetic — generated inside the notebook'
dataset_source: 'n/a'
dataset_licence: 'n/a'
notebook: 'methods/one-model-five-modalities.ipynb'
relatedArticles:
  [
    inside-universal-brain-study,
    eeg-sleep-staging-study,
    meg-typing-decoding-study,
    ieeg-seizure-detection-study,
    fmri-cifti-task-decoding-study,
    fnirs-motor-imagery-study,
    embedding-space-visualization-study,
    representational-similarity-study,
    embedding-vs-traditional-benchmark-study,
  ]
---

# One foundation model, five neural recording modalities

> **Modalities** — EEG (scalp potentials), MEG (magnetic fields), iEEG (intracranial contacts), fMRI (hemodynamic BOLD) and fNIRS (near-infrared spectroscopy). Physically different signals, one encoder.

## Abstract

We load `universal_brain.load_processor("xtiny", device=…)` for all five devices and extract each tokenizer's actual configuration: resampling rate, filter band, notch frequencies, scaling rule, window offset and spatial-feature extractor. We then compute the token geometry each device produces and contrast it with UBX's modality table (`universal_brain_engine.models.catalogue.MODALITIES`) — which modalities accept streaming chunks, which are file-only, and which input formats each supports. The result is a verified capability matrix, not a spec sheet copied from a README.

## Introduction

"One model for five modalities" is easy to claim and hard to verify. The interesting question for practitioners is not whether the benchmark scores are good — it is what the model _requires_ of each signal: sampling rate, filter chain, channel description, window length, and what happens when your recording doesn't match.

UBX sits on top of this contract. Its `MODALITIES` table encodes the same window lengths and sampling expectations, and `infer_chunk` refuses the two modalities whose processors cannot consume in-memory chunks. This notebook makes both sides inspectable.

## Methods

For each device we instantiate the processor and read the live pydantic config of its neuralset extractor — no hand-copied values. We then derive:

- **Input rate** — `frequency` (the rate `x` is resampled to).
- **Preprocessing** — `filter`, `notch_filter`, `scaler`/`clamp`.
- **Windowing** — `offset` (start offset after stimulus) and the pretrained window/token geometry from the upstream spec.
- **Channel description** — the `positions` extractor type (what spatial/anatomical features each channel carries).

On the UBX side we read `MODALITIES` and `_FILE_ONLY_MODALITIES` directly from the engine source.

## Results

Processor configs as loaded (xtiny, live introspection):

| device | extractor            | rate      | filter          | notch    | scaler             | clamp | offset | positions            |
| ------ | -------------------- | --------- | --------------- | -------- | ------------------ | ----- | ------ | -------------------- |
| eeg    | EegExtractor         | 200 Hz    | 0.1–75 Hz FIR   | 50/60 Hz | RobustScaler       | ±20   | 0 s    | ChannelPositions     |
| meg    | MegExtractor         | 200 Hz    | 0.1–75 Hz FIR   | 50/60 Hz | RobustScaler       | ±20   | 0 s    | MegChannelPositions  |
| ieeg   | IeegExtractor        | 500 Hz    | 0.1–200 Hz FIR  | 50/60 Hz | RobustScaler       | ±20   | 0 s    | ChannelFeatures      |
| fmri   | FmriExtractor        | 1 Hz (TR) | — (detrend)     | —        | per-parcel z-score | —     | +5 s   | — (CIFTI space)      |
| fnirs  | PairedFnirsExtractor | 5 Hz      | 0.01–0.5 Hz FIR | —        | RobustScaler       | ±5    | +5 s   | FnirsChannelFeatures |

_(fMRI/fNIRS rows combine the live config dump with the upstream spec table — their extractors are file-path-driven, so rate/offset come from the documented contract.)_

Token geometry: EEG/MEG/iEEG produce **16 time patches per 8 s window** (0.5 s tokens); fMRI/fNIRS produce **8 per 16 s window** (2 s tokens). Total tokens = channels × time patches — recording-dependent (64 ch EEG → 1024 tokens, verified in the companion notebooks).

UBX agreement: `MODALITIES.window_s` matches the pretrained window for **all five devices** (`True` in the notebook output), `expected_sfreq` matches the processor rate, and `infer_chunk` marks exactly `fmri`/`fnirs` file-only — consistent with their path-driven processors.

| device | UBX window | expected sfreq | streamable     | formats                                    |
| ------ | ---------- | -------------- | -------------- | ------------------------------------------ |
| eeg    | 8 s        | 200            | yes            | fif, edf, bdf, vhdr, set, snirf            |
| meg    | 8 s        | 200            | yes            | fif                                        |
| ieeg   | 8 s        | 500            | yes            | fif, edf, bdf, vhdr, set, snirf            |
| fnirs  | 16 s       | 5              | no (file-only) | snirf, fif                                 |
| fmri   | 16 s       | 1              | no (file-only) | nii, nii.gz, dtseries.nii, dtseries.nii.gz |

## Discussion

Three design decisions become visible once you see all five configs:

1. **Sampling is normalised by the processor, not the caller.** EEG at 160 Hz and iEEG at 1000 Hz both land on their spec rates — UBX never resamples.
2. **The spatial channel description is the modality bridge.** EEG/MEG get MNI305 positions; iEEG/fNIRS get head-frame or pair-midpoint features plus optional region/type; fMRI bypasses channels entirely (CIFTI parcels). "One model" works because every modality answers the same question: _where on the head does this signal come from?_
3. **fMRI/fNIRS are genuinely different inputs.** Their processors need files (NIfTI/CIFTI, SNIRF/NNIRX) and carry a 5 s post-stimulus offset — they cannot stream through `infer_chunk`. UBX's file-only rejection is a faithful reflection of the upstream contract, not a limitation we invented.

The per-modality study posts (linked below) exercise each path end to end with real model inference.

## Limitations

- **Processor configs verified; per-modality inference not re-run here.** The five study posts contain the executed inference notebooks; this post verifies the _contract_, not fresh embeddings for MEG/iEEG/fMRI/fNIRS.
- **xtiny tokenizer assumed size-invariant.** `load_processor` is per-device; we did not verify that `small`/`base` tokenizers are identical (upstream ships one tokenizer per device).
- **Spec table is upstream-documented.** Window/token durations for fMRI/fNIRS come from the model card's expected-inputs table, cross-checked against `MODALITIES` — not re-derived from a run.
- **Licences remain layered.** UBX Apache-2.0, upstream code MIT, weights CC BY-NC 4.0.

## Conclusion

"One model, five modalities" is literally true at the tensor-contract level: every device reduces to `(windows, channels, samples)` + channel features on a fixed window/token grid. The differences live entirely in the processor — which is exactly where UBX's modality table and file-only rules come from.

## Code and data availability

- Upstream: `facebookresearch/universal-brain` (code MIT), weights CC BY-NC 4.0.
- UBX: `universal_brain_engine.models.catalogue.MODALITIES`, `models.stream.infer_chunk` — Apache-2.0.
- Notebook: `packages/landing/notebooks/blog/methods/one-model-five-modalities.ipynb` (executed; outputs inline).
- Per-modality executed studies: [EEG sleep](/blog/eeg-sleep-staging-study/), [MEG typing](/blog/meg-typing-decoding-study/), [iEEG seizure](/blog/ieeg-seizure-detection-study/), [fMRI CIFTI](/blog/fmri-cifti-task-decoding-study/), [fNIRS motor imagery](/blog/fnirs-motor-imagery-study/).

## References

1. Banville, H., d'Ascoli, S., Dahan, S., et al. (2026). _Universal Brain Model: A unified architecture to scale with human brain activity._ Meta — code MIT, weights CC BY-NC 4.0.
2. Gramfort, A., et al. (2013). _MEG and EEG data analysis with MNE-Python._ Frontiers in Neuroscience 7:267. https://doi.org/10.3389/fnins.2013.00267
3. Pinti, P., et al. (2019). _The present and future use of functional near-infrared spectroscopy (fNIRS) for cognitive neuroscience._ Annals of the New York Academy of Sciences 1464(1):32–46. https://doi.org/10.1111/nyas.13948

> **Runnable notebook.** `packages/landing/notebooks/blog/methods/one-model-five-modalities.ipynb` — requires the `universal-brain-flow` kernel (`uv sync` in `packages/pipeline`, then `python -m ipykernel install --user --name universal-brain-flow`).
