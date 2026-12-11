---
title: 'Do neural foundation models actually help? Benchmarking against traditional methods'
description:
  'Controlled comparison on real EEG: frozen UB xtiny/tiny embeddings vs
  bandpower and variance features — same windows, labels, subject-independent
  splits and classifier. All near chance; embeddings cost ~500x more per window.'
date: '2026-12-10'
author: 'Hieu Doan'
category: 'methods'
tags: [benchmark, embeddings, eeg, decoding, reproducibility]
order: 17
data_provenance: real
acquisition: file-based
model_execution: actual
scientific_status: exploratory
dataset_name: 'EEG Motor Movement/Imagery Dataset (EEGMMIDB)'
dataset_source: 'https://physionet.org/content/eegmmidb/'
dataset_licence: 'ODC-By 1.0'
notebook: 'methods/embedding-vs-traditional-benchmark.ipynb'
relatedArticles:
  [
    eeg-decoding-bci-study,
    eeg-first-embedding-study,
    data-leakage-neuroscience-study,
    one-model-five-modalities-study,
  ]
---

# Do neural foundation models actually help? Benchmarking against traditional methods

> **Benchmark** — same data, same evaluation protocol, same classifier, multiple representations. **Subject-independent** — held-out subjects never appear in training.

## Abstract

On six EEGMMIDB motor-imagery subjects we compare four representations under identical windows, labels, splits and classifier: engine bandpower (320-d), per-channel variance (64-d), frozen UB `xtiny` (128-d) and `tiny` (192-d) embeddings. Under subject-independent group validation every method is near chance (balanced accuracy 0.500–0.533); `ub_tiny` leads leave-one-subject-out at 0.589 but within noise. Foundation-model embeddings cost ~500× more per window than bandpower. The useful conclusion is _where_ embeddings earn their cost — distributed-state and multi-modal tasks — not that they never do.

## Introduction

Foundation-model embeddings are sold as general-purpose neural features. The honest question is comparative: do they beat the cheap classical features they replace, on the same protocol? This article runs that comparison with deliberately simple baselines — bandpower and variance are floors, not ceilings — and reports cost alongside accuracy.

## Methods

- **Data/labels/windows**: identical to the decoding study — EEGMMIDB S001–S006 R07, non-overlapping 8 s windows, majority-overlap T1/T2 labels (90 windows, T1=44/T2=46).
- **Representations**: `bandpower` via `universal_brain_engine.analytics.features.bandpower` (5 bands × 64 ch, log-power, ~1 ms/window); `variance` (per-channel log-variance); `ub_xtiny` and `ub_tiny` frozen pooled embeddings (~540–582 ms/window CPU).
- **Evaluation**: `run_experiment` + `logistic_regression`, seed 0 — `validation="group"` (primary) and `"random"` (reference); plus leave-one-subject-out (LOSO) accuracy per representation; latency measured per window.

## Results

| representation | dim | group acc | group bal | random acc | LOSO mean | latency/window |
| -------------- | --- | --------- | --------- | ---------- | --------- | -------------- |
| bandpower      | 320 | 0.533     | 0.533     | 0.261      | 0.433     | ~1 ms          |
| variance       | 64  | 0.500     | 0.500     | 0.348      | 0.533     | ~0.1 ms        |
| **ub_xtiny**   | 128 | 0.500     | 0.500     | 0.304      | 0.533     | ~540 ms        |
| **ub_tiny**    | 192 | 0.533     | 0.533     | 0.522      | **0.589** | ~582 ms        |

Every method sits at chance under subject-independent evaluation; all LOSO confidence intervals overlap, so **no representation differs meaningfully from any other** — and `ub_xtiny` is nominally last after the correction. Bandpower's random-split collapse (0.261) illustrates small-sample instability, not a ranking.

## Discussion

1. **No measurable benefit on this task — confirmed after fixing our own bug.** An earlier draft fit the LOSO scaler on test folds, inflating `ub_xtiny`; corrected, it is nominally worst. All CIs overlap; the bottleneck is the task/protocol, not the representation.
2. **Cost is the only clear axis.** ~500× latency gap (FFT vs transformer) with no accuracy payoff _here_.
3. **Where embeddings plausibly win**: distributed-state tasks (sleep staging, seizure detection scored 1.000 in the modality studies), multi-modal inputs no single feature covers, and transfer without per-task feature design.
4. **Baselines are floors**: CSP+LDA — the canonical motor-imagery pipeline — was deliberately not implemented; a stronger classical baseline would likely beat everything here.
5. **The negative result is the contribution**: same data, same splits, same classifier, preprocessing leakage audited (including our own bug, fixed and disclosed), cost reported — the comparison the field needs more of.

> **Preprocessing caveat (audit M4).** The UB EEG extractor applies a 0.1–75 Hz FIR bandpass plus 50/60 Hz notch. The 0.1 Hz highpass FIR needs ~33 s of contiguous signal — **every windowed inference here (<33 s) runs with the highpass dropped** (`on_filter_too_long="drop"`), and windows under ~7 s additionally distort the notch FIR. Windowed embeddings therefore differ from file-mode inference, which sees ≥33 s segments. Treat windowed results as the streaming code path, not identical to file inference.

## Limitations

- **Six subjects, one task family** — internally valid, externally narrow.
- **Simple baselines** — not state-of-the-art classical pipelines; an earlier LOSO implementation had a scaler leakage bug, corrected and disclosed.
- **8 s windows around ~4 s trials** penalise all methods equally.
- **CPU latency only**; frozen representations only (no fine-tuning supported).

## Conclusion

On this benchmark frozen UB embeddings do not beat classical features — all near chance with overlapping uncertainty, `xtiny` nominally last after a preprocessing-leak fix — while costing ~500× more per window. Foundation-model embeddings earn their keep on distributed-state and multi-modal tasks; for narrow spectral paradigms, classical features remain the rational baseline. When they help, and when they don't: now there's evidence.

## Code and data availability

- Notebook: `packages/landing/notebooks/blog/methods/embedding-vs-traditional-benchmark.ipynb` (executed; outputs inline). Results CSV at `work/eeg-benchmark-study/benchmark-results.csv`. Data: EEGMMIDB (ODC-By 1.0).
- Related: [decoding pipeline](/blog/eeg-decoding-bci-study/) (the UB-only version of this experiment), [first embedding](/blog/eeg-first-embedding-study/), [data leakage](/blog/data-leakage-neuroscience-study/) (the validation protocol), [five modalities](/blog/one-model-five-modalities-study/).

## References

1. Goldberger, A. L., et al. (2000). _PhysioBank, PhysioToolkit, and PhysioNet._ Circulation 101(23):e215–e220.
2. Ang, K. K., et al. (2012). _Filter bank common spatial pattern (FBCSP) in BCI._ Conf. Proc. IEEE EMBC.
3. Banner, R., et al. (2026). _Universal Brain Model_ — upstream model (see inside-UB article for verified citation/licence).

> **Runnable notebook.** `packages/landing/notebooks/blog/methods/embedding-vs-traditional-benchmark.ipynb` — requires the `universal-brain-flow` kernel and the `work/` artefacts of the decoding study (or re-run it first; ~3 min total).
