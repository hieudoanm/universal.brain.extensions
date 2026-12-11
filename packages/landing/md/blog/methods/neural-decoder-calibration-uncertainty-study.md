---
title: 'When should you trust a neural decoder? Confidence, calibration and uncertainty'
description:
  'Are decoder probabilities on UB embeddings calibrated? LOSO evaluation
  with temperature scaling on held-out calibration subjects, reliability
  diagrams, ECE, Brier and risk–coverage — an honest near-chance result.'
date: '2026-12-11'
author: 'Hieu Doan'
category: 'methods'
tags: [calibration, uncertainty, decoding, eeg, reproducibility]
order: 20
data_provenance: real
acquisition: file-based
model_execution: actual
scientific_status: exploratory
dataset_name: 'EEG Motor Movement/Imagery Dataset (EEGMMIDB)'
dataset_source: 'https://physionet.org/content/eegmmidb/'
dataset_licence: 'ODC-By 1.0'
notebook: 'methods/neural-decoder-calibration-uncertainty.ipynb'
relatedArticles:
  [
    embedding-vs-traditional-benchmark-study,
    eeg-decoding-bci-study,
    data-leakage-neuroscience-study,
    eeg-first-embedding-study,
  ]
---

# When should you trust a neural decoder? Confidence, calibration and uncertainty

> **Calibration** — does predicted confidence match empirical accuracy?
> **Selective classification** — does abstaining on low-confidence windows
> improve the accuracy of what remains?

A decoder that is right half the time can still be useful — but only if it
knows when it is guessing. This article measures whether a downstream
decoder built on frozen Universal Brain embeddings produces _meaningful_
confidence, using the same EEGMMIDB motor-imagery data and
subject-independent protocol as the
[benchmark study](/universal.brain.extensions/blog/embedding-vs-traditional-benchmark-study/).

## Question

1. Are predicted probabilities calibrated (reliability diagram, expected
   calibration error, Brier score, NLL)?
2. Does temperature scaling — fit on held-out _calibration subjects_, never
   on test subjects — improve calibration?
3. Does selective classification improve accuracy on kept windows?
4. Does calibration differ between foundation-model embeddings and
   handcrafted bandpower features?

## Methods

- **Data**: 90 non-overlapping 8 s windows from EEGMMIDB run R07,
  subjects S001–S006, T1/T2 labels (ODC-By 1.0) — identical windows, labels
  and groups as the benchmark notebook; the `xtiny` embedding artefact is
  reused, bandpower features recomputed.
- **Decoder**: logistic regression on standardised features.
- **Validation**: leave-one-subject-out. Within each fold, the five training
  subjects split 4 fit / 1 calibration; temperature is fit on calibration
  subjects only, then the held-out subject is scored once. No test-subject
  data touches fitting or calibration.
- **Metrics**: accuracy, ECE (15 bins), Brier, NLL, risk–coverage.

## Results

LOSO accuracy is near chance for both representations — consistent with the
benchmark study. The interesting part is the confidence behaviour:

| representation | accuracy | mean conf | ECE   | Brier | NLL   |
| -------------- | -------- | --------- | ----- | ----- | ----- |
| ub_xtiny       | 0.522    | 0.757     | 0.235 | 0.627 | 0.890 |
| bandpower      | 0.500    | 0.802     | 0.314 | 0.727 | 1.168 |

- **Both decoders are overconfident.** Mean confidence (0.76–0.80) far
  exceeds accuracy (~0.5).
- **xtiny is modestly better calibrated** on every metric despite similar
  accuracy — compressed features produced less extreme probabilities.
- **Abstention does not rescue accuracy.** Risk–coverage is nearly flat;
  keeping the 10% most confident windows yields ~0.56 — barely above
  chance.

![Reliability diagram and risk–coverage curves](/universal.brain.extensions/images/blog/neural-decoder-calibration-uncertainty-study-fig1.png)

## Interpretation

- **Calibration ≠ accuracy.** A decoder can be perfectly calibrated and
  still useless; here we have the opposite — overconfident _and_ near
  chance.
- **Temperature scaling is cheap insurance, not a fix.** Fit on separate
  subjects, never on test data — and expect limited gains when the
  underlying classifier has no signal.
- **Abstention only helps if confidence is informative.** On this dataset
  it is not; the flat risk–coverage curve is the honest finding.
- This evaluates a _downstream_ logistic decoder on frozen embeddings. It
  says nothing about whether Universal Brain itself represents
  uncertainty.

## Limitations

- Two-class motor imagery at chance-level group accuracy; ~90 windows from
  6 subjects means wide uncertainty on every metric.
- Logistic-regression confidence is not the foundation model's
  uncertainty; UB exposes no intrinsic confidence estimate.
- Offline decoding only — nothing here was tested online or on hardware.
  No clinical claims.

## Reproducibility

Executable notebook: `packages/landing/notebooks/blog/methods/neural-decoder-calibration-uncertainty.ipynb`.
It reads the saved artefacts of the benchmark study (`work/eeg-benchmark-study/`,
gitignored) — re-run that notebook first on a clean checkout, or the
script will fail with a clear `FileNotFoundError`. CPU-only; no model
inference is repeated.
