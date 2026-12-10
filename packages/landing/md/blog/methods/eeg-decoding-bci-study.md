---
title: 'From neural embeddings to decoding: a motor-imagery pipeline on real EEG'
description:
  'End-to-end offline decoding on six EEGMMIDB subjects: real UB xtiny embeddings,
  majority-overlap labels, subject-independent group validation — an honest
  chance-level negative result with the full pipeline shown.'
date: '2026-12-10'
author: 'Hieu Doan'
category: 'methods'
tags: [decoding, bci, eeg, validation, negative-result]
order: 16
notebook: 'methods/eeg-decoding-bci.ipynb'
relatedArticles:
  [
    eeg-first-embedding-study,
    data-leakage-neuroscience-study,
    live-eeg-streaming-study,
    embedding-vs-traditional-benchmark-study,
  ]
---

# From neural embeddings to decoding: a motor-imagery pipeline on real EEG

> **Offline decoding** — train a classifier on recorded windows and evaluate it on held-out data. **Subject-independent** — test subjects never appear in training. This is the decoding _stage_ of a BCI, not a working BCI.

## Abstract

We build a complete decoding pipeline on real data: six PhysioNet EEGMMIDB subjects → 64 ch EEG → `xtiny` pooled embeddings → majority-overlap trial labels → `run_experiment` with subject-independent group validation. Result: **chance-level** subject-independent accuracy (0.500) and below-chance even under a leaky random split (0.304). The pipeline is correct and leakage-safe; the frozen representation is not sufficient for this paradigm at 8 s windows — an honest negative result that motivates the benchmark article.

## Introduction

"Embeddings → decoder" is the claimed value proposition of neural foundation models. This article tests it end-to-end on a real public dataset with the strictest reasonable evaluation: whole subjects held out. It also demonstrates the label-alignment machinery (`events`, majority-overlap policy) that event-driven datasets need.

## Methods

- **Data**: EEGMMIDB runs S001R07–S006R07 — imagined left/right fist, T1/T2 annotations (~4 s trials), 64 ch @ 160 Hz, ODC-By 1.0.
- **Windows**: non-overlapping 8 s (model-native context; no shared samples between windows).
- **Labels**: annotation with maximum overlap ≥ 2 s per window; rest/mixed dropped.
- **Evaluation**: `run_experiment`, `logistic_regression`, seed 0 — `validation="group"` (subjects held out), `"temporal"`, and `"random"` (leaky reference).

## Results

90 windows (15/subject), labels T1=44 / T2=46, mean inference latency 540 ms/window CPU:

```
group (subject holdout)    acc=0.500 bal=0.500 f1=0.384
temporal (block split)     acc=0.304 bal=0.295 f1=0.270
random (leaky reference)   acc=0.304 bal=0.307 f1=0.303
```

Subject-independent decoding is **exactly chance**; even the leaky split stays below chance — frozen `xtiny` pooled embeddings do not decode these trials in 8 s windows.

## Discussion

1. **Subject-independent generalisation fails completely** — no subject-invariant direction exists in this pooled space for this paradigm.
2. **Even within-subject decoding fails** (random 0.304 < 0.5) — likely the 8 s window diluting ~4 s trials, pooled averaging discarding token-level temporal structure, and/or label noise at trial boundaries.
3. **What would probably help** (unvalidated here): trial-matched windows, token-level features, spatial filtering (CSP), larger checkpoints.
4. **BCI framing**: this is the decoding stage evaluated offline — no streaming, no hardware, no online loop. Honest scope.

## Limitations

- **Six subjects, one run each** — wide uncertainty; a methods demonstration, not a BCI benchmark.
- **4 s trials in 8 s windows** — structural mismatch affects every method equally.
- **Frozen encoder + linear head only**; single dataset/task family.

## Conclusion

A complete leakage-safe decoding pipeline takes ~90 lines on UBX primitives. On EEGMMIDB motor imagery it produces chance-level subject-independent accuracy — the pipeline works, the representation doesn't (yet) for this paradigm.

## Code and data availability

- Notebook: `packages/landing/notebooks/blog/methods/eeg-decoding-bci.ipynb` (executed; outputs inline). Data: PhysioNet EEGMMIDB S001–S006 R07 (ODC-By 1.0), downloaded to gitignored `work/eegmmidb/`.
- Related: [first embedding](/blog/eeg-first-embedding-study/) (the single-subject version of this path), [data leakage](/blog/data-leakage-neuroscience-study/) (why group validation is the honest metric), [benchmark](/blog/embedding-vs-traditional-benchmark-study/) (embeddings vs classical features on the same data).

## References

1. Goldberger, A. L., et al. (2000). _PhysioBank, PhysioToolkit, and PhysioNet._ Circulation 101(23):e215–e220 — EEGMMIDB.
2. Pfurtscheller, G., & Neuper, C. (2001). _Motor imagery and direct brain-computer communication._ Proc. IEEE 89(7):1123–1134.

> **Runnable notebook.** `packages/landing/notebooks/blog/methods/eeg-decoding-bci.ipynb` — requires the `universal-brain-flow` kernel; downloads the six EDF files (~15 MB total) on first run.
