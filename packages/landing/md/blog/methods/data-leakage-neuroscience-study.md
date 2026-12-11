---
title: 'The hidden danger of data leakage in neuroscience machine learning'
description:
  'A minimal synthetic demonstration of subject leakage: random and temporal
  splits score a perfect 1.000 while the honest group split lands at chance —
  run through UBX run_experiment with real metrics.'
date: '2026-12-10'
author: 'Hieu Doan'
category: 'methods'
tags: [validation, leakage, reproducibility, evaluation]
order: 11
data_provenance: synthetic
acquisition: simulated
model_execution: actual
scientific_status: methodological
dataset_name: 'Synthetic — generated inside the notebook'
dataset_source: 'n/a'
dataset_licence: 'n/a'
notebook: 'methods/data-leakage-neuroscience.ipynb'
relatedArticles:
  [
    eeg-sleep-staging-study,
    live-eeg-streaming-study,
    inside-universal-brain-study,
    embedding-space-visualization-study,
    reproducibility-audit-study,
    eeg-decoding-bci-study,
    embedding-vs-traditional-benchmark-study,
  ]
---

# The hidden danger of data leakage in neuroscience machine learning

> **Data leakage** — when information from the test set reaches the training procedure, inflating accuracy beyond what the model would achieve on genuinely new data. In neuroimaging the usual culprits are subject overlap, temporal overlap and preprocessing fitted on all data.

## Abstract

We construct 240 synthetic 128-d embeddings for 4 subjects × 2 conditions × 30 windows, where each subject has a strong idiosyncratic embedding offset and the class signal is deliberately weak. A logistic-regression decoder is evaluated under three strategies exposed by `universal_brain_engine.experiments.runner.run_experiment`: `random` (subject leakage), `group` (subjects held out), and `temporal` (block split in time). Random and temporal splitting both score a perfect 1.000 balanced accuracy; the group split — the only honest one here — lands at exactly chance (0.500). The same parameters exist in the Studio experiment workflow.

## Introduction

Neuroscience datasets are _grouped_ by construction: windows come from subjects, subjects come from sessions, sessions contain overlapping epochs. Standard `train_test_split` ignores all of that. The result is a classifier that learns "what subject S3 looks like" rather than "what condition B looks like" — and scores well on windows from S3 it has already seen.

UBX's experiment runner makes the choice explicit: `split`/`validation` parameters, `groups` for subject/session ids, `embargo_windows` for temporal buffers, and warnings when a random split is requested on grouped data. This notebook demonstrates why each exists — with synthetic data, so every number is reproducible and nothing is a real (unverifiable) result.

## Methods

### Synthetic data (clearly synthetic)

- 4 subjects, 2 conditions, 30 epochs per cell → 240 windows, 128-d embeddings.
- Each window: `x = subject_offset + 0.3 × class_direction + noise(0.5)`.
- Subject offsets are large and random — a subject classifier alone reaches high accuracy; the _class_ signal is weak by design.
- Windows are ordered **time-major** (every subject records each epoch together), so a temporal split sees all subjects on both sides — subject leakage remains.

### Evaluation

`run_experiment(..., model="logistic_regression", labels=…, groups=…)` under:

| strategy                | what it does                                | leakage risk                                  |
| ----------------------- | ------------------------------------------- | --------------------------------------------- |
| `validation="random"`   | stratified random split                     | same subject in train+test                    |
| `validation="group"`    | whole subjects held out                     | none across subjects                          |
| `validation="temporal"` | block split: early windows train, late test | none temporally — **but not across subjects** |

`groups` carries the subject id per window. Metrics: accuracy, balanced accuracy, macro F1.

## Results

240 synthetic windows (4 subjects × 2 conditions × 30 epochs, 128-d), logistic regression, seed 0:

```
random     acc=1.000 bal=1.000 f1=1.000   ! random split may place same-group samples in train and test
group      acc=0.500 bal=0.500 f1=0.333   ! group split: 1/4 groups held out
temporal   acc=1.000 bal=1.000 f1=1.000   ! temporal split: test windows are strictly later than train
```

The random and temporal splits both score a **perfect 1.000** — the classifier identifies subjects, not conditions, and every subject appears on both sides of either split. The group split holds out one whole subject and lands at **exactly chance (0.500 balanced accuracy)**: with subject identity removed, only the deliberately weak class direction remains.

## Discussion

The three numbers tell the whole story. The random split lets the classifier memorise subject offsets — windows from subj0 appear in both train and test, so "which subject" is a free feature. The temporal (block) split does **not** fix this: because every subject recorded every epoch, all four subjects appear on both sides of the time boundary — the held-out tail still leaks subject identity, and the score stays inflated. Only the group split removes the cheat: each subject is either fully in train or fully in test, so the model must use the (deliberately weak) class direction — and scores near chance. Temporal splits guard against _drift_ leakage; they say nothing about _subject_ leakage — hence `group` remains the honest default whenever subject ids exist.

Two practical takeaways for UBX users:

- **Pass `groups` whenever windows belong to subjects/sessions.** `run_experiment` warns on random splits over grouped data precisely because this inflation is silent otherwise.
- **Overlapping windows need `embargo_windows`.** Adjacent windows share samples; without an embargo the boundary between train and test is porous even under a block split — `run_experiment` computes the minimum embargo from window duration and hop and fails `validation="temporal"` if it isn't met.

This is why the experiment record stores the validation strategy alongside the metrics — a number without its split protocol is not reproducible.

## Limitations

- **Synthetic embeddings.** The effect size is constructed, not measured; real neural embeddings may leak differently (e.g. via session drift rather than subject offset). The _mechanism_ — group structure defeating random splits — is what transfers.
- **One model, one dataset shape.** Logistic regression on 240×128 is a demonstration, not a benchmark; the warning behaviour and split semantics are what matter.
- **Group split ≠ domain generalisation.** Holding out subjects tests generalisation to _new subjects_; it says nothing about within-subject decoding, which may be the actual goal — choose the validation that matches the deployment scenario.
- **Ordering matters.** The demonstration depends on windows being interleaved across subjects in time; real datasets rarely are this clean — inspect your window ordering before trusting any split.

## Conclusion

Data leakage in neuroimaging ML is mostly a _protocol_ failure, not a modelling one. Making the split strategy explicit — random, group, temporal, with embargo — turns an invisible source of inflated accuracy into a reported, reproducible choice. UBX's `run_experiment` exposes exactly those knobs; this notebook shows what each one buys you.

## Code and data availability

- Engine: `universal_brain_engine.experiments.runner.run_experiment` — Apache-2.0.
- Notebook: `packages/landing/notebooks/blog/methods/data-leakage-neuroscience.ipynb` (executed; outputs inline). Embeddings are synthetic — no human data used.
- Related: [sleep-staging study](/blog/eeg-sleep-staging-study/) uses `validation="stratified"` with the overlap warning surfaced; [live-streaming post](/blog/live-eeg-streaming-study/) shows the same warning on event-aligned labels.

## References

1. Hastie, T., Tibshirani, R., & Friedman, J. (2009). _The Elements of Statistical Learning_, 2nd ed., Springer — §7.10 cross-validation pitfalls (grouped data).
2. Varoquaux, G. (2018). _Cross-validation failure: small sample sizes lead to large error bars._ NeuroImage 180:68–77. https://doi.org/10.1016/j.neuroimage.2017.06.061
3. Pedregosa, F., et al. (2011). _Scikit-learn: Machine learning in Python._ JMLR 12:2825–2830 — `GroupKFold`, `embargo` semantics in `TimeSeriesSplit`.

> **Runnable notebook.** `packages/landing/notebooks/blog/methods/data-leakage-neuroscience.ipynb` — requires the `universal-brain-flow` kernel (`uv sync` in `packages/pipeline`, then `python -m ipykernel install --user --name universal-brain-flow`).
