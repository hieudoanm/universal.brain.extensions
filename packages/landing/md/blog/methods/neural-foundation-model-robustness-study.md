---
title: 'How robust are neural foundation models to imperfect recordings?'
description:
  'Controlled perturbations on real EEG — noise, channel dropout — through
  actual UB inference. Embeddings barely move (cosine ≥0.86 even at 0 dB
  SNR), but stability is not preserved information.'
date: '2026-12-11'
author: 'Hieu Doan'
category: 'methods'
tags: [robustness, eeg, embeddings, perturbations, reproducibility]
order: 19
data_provenance: real
acquisition: file-based
model_execution: actual
scientific_status: exploratory
dataset_name: 'EEG Motor Movement/Imagery Dataset (EEGMMIDB)'
dataset_source: 'https://physionet.org/content/eegmmidb/'
dataset_licence: 'ODC-By 1.0'
notebook: 'methods/neural-foundation-model-robustness.ipynb'
relatedArticles:
  [
    eeg-decoding-bci-study,
    embedding-vs-traditional-benchmark-study,
    neural-decoder-calibration-uncertainty-study,
    live-eeg-streaming-study,
  ]
---

# How robust are neural foundation models to imperfect recordings?

> **Robustness** — do embeddings stay useful when recordings are noisy,
> incomplete or shorter than ideal?

Real neural recordings are never perfect: sensor noise, dropped channels,
impedance problems, variable windows. This article takes documented copies
of real EEG, applies controlled degradations, runs **actual** Universal
Brain inference on every variant, and measures how far the embeddings
move — and whether a decoder trained on clean data survives.

## Question

1. How sensitive are `xtiny` embeddings to additive noise at plausible
   SNRs?
2. What happens when channels drop out?
3. Does a decoder trained on clean embeddings transfer to perturbed
   inputs?

## Methods

- **Data**: EEGMMIDB R07, subjects S001–S003 (subset for runtime), 15
  non-overlapping 8 s windows each = 45 windows per condition
  (ODC-By 1.0).
- **Perturbations** (deterministic, seed=0, applied to windowed data):
  - `snr20`/`snr10`/`snr0`: additive Gaussian noise at 20/10/0 dB SNR.
  - `drop25`/`drop50`: zero 25%/50% of channels.
- **Metrics**: cosine similarity and L2 displacement vs the clean
  embedding; downstream T1/T2 logistic decoding — trained on clean
  embeddings of the other subjects, tested on the perturbed held-out
  subject (leave-one-subject-out).
- **Caveat**: `infer_chunk` requires ≥8 s for the EEG device, so shorter
  windows cannot be tested through this path; window-size sensitivity is
  covered (with its filtering confound) in the
  [temporal representations](/universal.brain.extensions/blog/temporal-representations-study/)
  study.

## Results

| condition | cosine sim | L2 displacement |
| --------- | ---------- | --------------- |
| snr20     | 0.9988     | 0.362           |
| snr10     | 0.9794     | 1.589           |
| snr0      | 0.8569     | 4.431           |
| drop25    | 0.9995     | 0.254           |
| drop50    | 0.9991     | 0.352           |

Downstream LOSO accuracy (decoder trained on clean, tested on perturbed):

| condition | accuracy |
| --------- | -------- |
| clean     | 0.444    |
| snr20     | 0.467    |
| snr10     | 0.511    |
| snr0      | 0.489    |
| drop25    | 0.444    |
| drop50    | 0.422    |

![Embedding stability under perturbation](/universal.brain.extensions/images/blog/neural-foundation-model-robustness-study-fig1.png)

## Interpretation

- **Embeddings are remarkably stable.** Even at 0 dB SNR mean cosine
  similarity stays 0.857; channel dropout barely moves them (≥0.999). The
  encoder compresses aggressively — which also means it discards fine
  detail.
- **Stability ≠ preserved information.** High cosine similarity says the
  vector barely moved, not that perturbation-relevant content survived.
- **Decoder transfer is flat — because the task is near chance anyway.**
  There is no decoding signal to degrade on this subset.
- During inference the documented preprocessing behaviour appears: the
  0.1 Hz highpass FIR (33 s) is dropped on every 8 s window — expected,
  logged, not suppressed.

## Limitations

- 3 subjects × 15 windows — small; perturbations are controlled, not
  naturally occurring artefacts.
- Channel dropout zeroes channels rather than removing them; true
  missing-channel handling may differ.
- EEG only, one run; no claim about other modalities.

## Reproducibility

Executable notebook:
`packages/landing/notebooks/blog/methods/neural-foundation-model-robustness.ipynb`.
Requires the EEGMMIDB files under `work/eegmmidb/` (gitignored, ODC-By 1.0)
— see the decoding article for the download step. CPU-only; ~2 min of
inference for 270 windows.
