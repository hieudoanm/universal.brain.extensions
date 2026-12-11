---
title: 'Can one foundation model represent different neural modalities in a comparable space?'
description:
  'Do UB embeddings for EEG, MEG, iEEG, fMRI and fNIRS share a comparable
  space? Distributional geometry says compatible shape — and modality is
  trivially decodable, which is exactly the problem.'
date: '2026-12-11'
author: 'Hieu Doan'
category: 'methods'
tags: [cross-modal, embeddings, multimodal, eeg, meg, fmri, reproducibility]
order: 18
data_provenance: mixed
acquisition: file-based
model_execution: actual
scientific_status: exploratory
dataset_name: 'Synthetic modality studies + EEGMMIDB (see modality articles)'
dataset_source: 'https://physionet.org/content/eegmmidb/'
dataset_licence: 'ODC-By 1.0 (EEG arm); synthetic otherwise'
notebook: 'methods/cross-modal-neural-representations.ipynb'
relatedArticles:
  [
    one-model-five-modalities-study,
    representational-similarity-study,
    embedding-space-visualization-study,
    eeg-decoding-bci-study,
  ]
---

# Can one foundation model represent different neural modalities in a comparable space?

> **Cross-modal representations** — do embeddings from different recording
> modalities occupy a shared, comparable space, or merely share a
> dimensionality?

Universal Brain accepts five neural modalities through modality-specific
input projections into a shared encoder. But support for multiple
modalities does not automatically mean the resulting embeddings are
_comparable_. This article measures what the saved `xtiny` pooled
embeddings from our five modality studies plus real EEG actually look like
geometrically — and is explicit about what cannot be concluded without
paired multi-modal data.

## Question

1. Do all modalities produce the same pooled dimensionality, with
   comparable distributions (norms, per-dimension variance, effective rank)?
2. How is joint embedding variance partitioned — by modality or by
   within-modality structure?
3. Can modality identity be decoded from embeddings — and is that
   informative or trivial?
4. What would a real cross-modal alignment test require?

## Methods

- **Embeddings**: saved `xtiny` mean-pooled embeddings from the five
  modality study notebooks (synthetic recordings, real inference) plus the
  real-EEG `xtiny` artefact from the decoding study — 149 windows × 128-d
  total.
- **Caveat**: each modality arm is a _different synthetic generator and a
  different task_. There is no shared stimulus, participant or condition
  across modalities, so cross-modal representational similarity analysis is
  impossible by design. This measures _distributional_ compatibility only.
- **Modality classification**: logistic regression, stratified 5-fold,
  balanced accuracy.

## Results

| modality  | n   | norm mean | eff. rank |
| --------- | --- | --------- | --------- |
| eeg_real  | 90  | 8.39      | 22.1      |
| eeg_synth | 9   | 8.92      | 2.0       |
| meg       | 12  | 8.81      | 3.6       |
| ieeg      | 24  | 9.28      | 1.8       |
| fmri      | 6   | 9.57      | 1.6       |
| fnirs     | 8   | 9.31      | 4.8       |

- **Shape compatibility is real**: all arms emit 128-d vectors with
  comparable L2 norms (8.4–9.6).
- **Geometry is source-dominated**: centroid cosine similarity between
  modalities is low (most pairs 0.05–0.47; the two EEG arms reach 0.69 —
  same modality, different data). Cross-modal centroids are nearly
  orthogonal.
- **Modality is trivially decodable**: balanced accuracy **1.000** —
  expected, since each arm is a different generator. Embeddings preserve
  _recording-source_ information; that is not evidence of shared neural
  semantics.
- Joint PCA: 2 components explain 54% of variance; the scatter separates by
  recording, not by shared structure.

![Joint PCA and embedding norms by modality](/universal.brain.extensions/images/blog/cross-modal-neural-representations-study-fig1.png)

## Interpretation

- **Compatible shape, unproven semantics.** Equal dimensionality and
  similar norms are necessary but far from sufficient for comparable
  representations.
- **No evidence of a shared semantic space.** Cross-modal separability
  reflects the _sources_, not neural content.
- **What would be needed**: paired or shared-stimulus multi-modal
  recordings (simultaneous EEG–fMRI, EEG–fNIRS) to test representational
  alignment properly. Until then, the honest claim is _shape
  compatibility_.

## Limitations

- All non-EEG inputs are synthetic; the EEG arm mixes real and synthetic —
  modality differences confound data-source differences.
- Small n per modality (6–24 windows except EEG=90).
- Pooled embeddings discard token-level structure; token embeddings may
  behave differently.

## Reproducibility

Executable notebook:
`packages/landing/notebooks/blog/methods/cross-modal-neural-representations.ipynb`.
Reads saved embedding artefacts from the modality study notebooks
(`work/`, gitignored) — re-run those notebooks first on a clean checkout.
CPU-only; no new model inference.
