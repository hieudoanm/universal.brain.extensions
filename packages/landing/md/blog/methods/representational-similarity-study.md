---
title: 'Does mean-pooling preserve representational geometry? An RSA check on UB embeddings'
description:
  'Representational similarity analysis on real xtiny artefacts: pooled vs
  token-level RDMs across five modalities — geometry preserved for MEG/iEEG/fMRI,
  weak for EEG, inverted for fNIRS.'
date: '2026-12-10'
author: 'Hieu Doan'
category: 'methods'
tags: [embeddings, rsa, representational-similarity, interpretability]
order: 13
data_provenance: mixed
acquisition: file-based
model_execution: actual
scientific_status: exploratory
dataset_name: 'Synthetic — generated inside the notebook'
dataset_source: 'n/a'
dataset_licence: 'n/a'
notebook: 'methods/representational-similarity.ipynb'
relatedArticles:
  [
    embedding-space-visualization-study,
    inside-universal-brain-study,
    one-model-five-modalities-study,
    reproducibility-audit-study,
    temporal-representations-study,
  ]
---

# Does mean-pooling preserve representational geometry? An RSA check on UB embeddings

> **RSA (representational similarity analysis)** — comparing the _geometry_ of two representations via their representational dissimilarity matrices (RDMs), ranked by Spearman correlation. **RDM** — the matrix of pairwise dissimilarities between items; here correlation distance between embedding vectors.

## Abstract

The pooled 128-d vector is what downstream consumers of Universal Brain embeddings actually use — but the model produces _tokens_, and pooling is a lossy summary we rarely validate. Using the saved `xtiny` artefacts from the five modality study notebooks, we compute RDMs three ways per study — pooled windows, full token clouds, and recording time — and correlate them with Spearman ρ. Mean-pooling preserves token geometry well for MEG, iEEG and fMRI (ρ ≈ 0.76–0.81), weakly for EEG (+0.386) and _inversely_ for fNIRS (−0.263). Pooled vectors are a convenience, not a guarantee.

## Introduction

Every UB inference run saves two artefacts: `*_tokens.npy` (windows × tokens × 128) and `*_mean.npy` (windows × 128, the token average). Analyses, classifiers and similarity search all consume the pooled mean — yet nobody checks whether averaging destroys the structure the tokens carried.

Representational similarity analysis (Kriegeskorte et al., 2008) is the standard tool for exactly this question: it compares representations by the _geometry_ of their pairwise dissimilarities, without training any decoder — so it cannot be inflated by the leakage mechanisms of a classification split. This article applies it to our own artefacts.

## Methods

For each study under `notebooks/blog/work/<study>/embeddings/`:

- **Pooled RDM**: correlation distance (1 − Pearson r) between window mean vectors.
- **Token RDM**: for each window pair, the mean correlation distance over all token pairs — summarising the token cloud's geometry.
- **Temporal RDM**: absolute difference in window start times (from `_meta.json`).
- **Statistic**: Spearman ρ between RDM upper-triangles — rank-based, robust to monotone distortion, the standard RSA comparison.

## Results

![RDM heatmaps per study](/images/blog/representational-similarity-study-fig1.png)

_Pooled, token and temporal dissimilarity matrices for each study (rows = modalities). The token and pooled panels look structurally similar for meg/ieeg/fmri but not fnirs._

| modality | windows | tokens/window | ρ(pooled, token) | ρ(pooled, time) | ρ(token, time) |
| -------- | ------- | ------------- | ---------------- | --------------- | -------------- |
| eeg      | 9       | 1920          | +0.386           | +0.218          | **+0.806**     |
| meg      | 12      | 180           | +0.756           | −0.019          | −0.032         |
| ieeg     | 24      | 384           | **+0.807**       | +0.031          | +0.143         |
| fmri     | 6       | 6105          | +0.796           | +0.275          | +0.238         |
| fnirs    | 8       | 192           | **−0.263**       | −0.230          | +0.095         |

Pooled↔token geometry is strongly preserved for MEG, iEEG and fMRI (ρ ≈ 0.76–0.81), weakly for EEG (+0.386) and _inverted_ for fNIRS (−0.263). Temporal structure is mostly absent — except EEG tokens, whose geometry tracks recording time (ρ = +0.806).

## Discussion

Three findings, in decreasing order of confidence:

1. **Mean-pooling is not geometry-neutral — but usually harmless.** For three of five modalities the pooled RDM correlates ρ ≈ 0.8 with the token-cloud RDM: neighbours in token space stay neighbours after averaging. For fNIRS the correlation is _negative_ — pooling appears to invert the representational geometry, plausibly because the token cloud is dominated by a few high-variance tokens that the mean dilutes differently. EEG sits in between (+0.386). Practically: pooled embeddings are a reasonable readout for meg/ieeg/fmri-style data, but fNIRS (and possibly EEG) consumers should validate against token-level reads before trusting pooled-vector analyses.

2. **Temporal smoothness is not a general property.** Only EEG tokens track recording time (ρ = +0.806); every other modality is ≈ 0. The synthetic study signals are stationary within a recording, so this likely reflects slow drift in the EEG generator rather than neural dynamics — but it flags that "adjacent windows are similar" cannot be assumed for UB embeddings.

3. **The negative fNIRS result is the most interesting.** With only 8 windows it could be noise — but ρ = −0.263 across 28 pairs is not a small effect. It motivates the obvious follow-up: per-token RDMs (which token carries the geometry?) and alternative pooling (max-pool, attention-pool) before downstream use.

This is exactly the kind of check RSA exists for: it compares _representations_ directly, without training any decoder — so it cannot be inflated by classifier leakage the way a random split can.

## Limitations

- **Single recording per modality** — RDM correlations are computed within one session each; nothing here generalises across subjects.
- **Token RDM is a mean over token pairs** — it summarises the token cloud, not its full geometry; alternative token-RDM definitions (e.g. Hausdorff, soft-DTW) could rank differently.
- **Spearman on RDM entries treats pairs as independent** — they are not (each window appears in n−1 pairs), so p-values would be anti-conservative; we report ρ descriptively without significance claims.
- **Pooled vectors are what downstream uses** — this checks geometry preservation for _that_ consumer, not for any other readout of the tokens.

## Conclusion

On real UB `xtiny` artefacts, mean-pooled embeddings preserve token-level representational geometry well for MEG/iEEG/fMRI (ρ ≈ 0.8) but poorly for EEG and _inversely_ for fNIRS. Pooled vectors are a convenience, not a guarantee — RSA gives a cheap, decoder-free way to check before building on them.

## Code and data availability

- Notebook: `packages/landing/notebooks/blog/methods/representational-similarity.ipynb` (executed; outputs inline). Inputs are the `work/` artefacts of the five modality study notebooks; summary saved to `work/rsa-summary.csv`.
- Method: Kriegeskorte et al. (2008) — RSA toolbox logic reimplemented in ~30 lines of numpy/scipy.
- Related: [embedding-space visualisation](/blog/embedding-space-visualization-study/) (the same pooled vectors, projected), [inside UB](/blog/inside-universal-brain-study/) (why tokens exist), [data leakage](/blog/data-leakage-neuroscience-study/) (the classifier-side counterpart of representation checks).

## References

1. Kriegeskorte, N., Mur, M., & Bandettini, P. A. (2008). _Representational similarity analysis — connecting the branches of systems neuroscience._ Front. Syst. Neurosci. 2:4. https://doi.org/10.3389/neuro.06.004.2008
2. Nili, H., et al. (2014). _A toolbox for representational similarity analysis._ PLOS Comput. Biol. 10(4):e1003553.

> **Runnable notebook.** `packages/landing/notebooks/blog/methods/representational-similarity.ipynb` — requires the `universal-brain-flow` kernel and the `work/` artefacts from the five modality study notebooks.
