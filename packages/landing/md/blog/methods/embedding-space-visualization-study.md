---
title: 'Seeing the embedding space: visualising Universal Brain representations across five modalities'
description:
  'PCA, UMAP and t-SNE of 59 real xtiny pooled embeddings from the five
  modality studies — unsupervised clusters match modality labels with ARI 1.000,
  and what that does and does not prove.'
date: '2026-12-10'
author: 'Hieu Doan'
category: 'methods'
tags: [embeddings, visualisation, umap, pca, interpretability]
order: 12
data_provenance: mixed
acquisition: file-based
model_execution: actual
scientific_status: exploratory
dataset_name: 'Synthetic — generated inside the notebook'
dataset_source: 'n/a'
dataset_licence: 'n/a'
notebook: 'methods/embedding-space-visualization.ipynb'
relatedArticles:
  [
    one-model-five-modalities-study,
    inside-universal-brain-study,
    data-leakage-neuroscience-study,
    representational-similarity-study,
  ]
---

# Seeing the embedding space: visualising Universal Brain representations across five modalities

> **Embedding** — the fixed-length vector a model produces per window; here the 128-d pooled output of UB `xtiny`. **ARI (adjusted Rand index)** — agreement between two clusterings, 1.0 = identical, 0.0 = chance.

## Abstract

We pool the `xtiny` embeddings saved by the five modality study notebooks — 59 windows × 128 dimensions across EEG, MEG, iEEG, fMRI and fNIRS — and project them with PCA, UMAP and t-SNE using `universal_brain_engine.analytics.embeddings`. The modalities separate cleanly in every projection, and unsupervised KMeans (k=5) recovers them perfectly (ARI = 1.000, silhouette = 0.666). Because each modality contributes a single recording of a single task, the result demonstrates _modality encoding_ — not semantic generalisation — a distinction the article makes explicit.

## Introduction

A foundation model's embedding space is its main interface: downstream decoders, similarity search and anomaly detection all operate on these vectors. But a 128-d vector is not interpretable by inspection — you need projections. This article asks a deliberately simple question: _do embeddings from different acquisition modalities occupy different regions of the space?_

The data already exists: each modality study notebook ran real `xtiny` inference and saved pooled embeddings under `work/<study>/embeddings/*_mean.npy`. The engine's `analytics.embeddings` module (`pca`, `umap`, `tsne`, `cluster`) was built for exactly this artefact type — this notebook exercises it end-to-end.

## Methods

- **Data**: 5 pooled embedding files, one per modality study — EEG 9, MEG 12, iEEG 24, fMRI 6, fNIRS 8 windows (59 × 128, float32).
- **Preprocessing**: `StandardScaler` per feature, matching the engine helpers.
- **Projections**: PCA (3 components), UMAP (`n_neighbors=15`, `min_dist=0.1`, `random_state=0`), t-SNE (`perplexity=19.7`, `init='pca'`) — the same parameters `analytics.embeddings` exposes.
- **Clustering**: `KMeans(k=5)`, evaluated against modality labels with adjusted Rand index and silhouette score.

## Results

![PCA, UMAP and t-SNE projections of the pooled embeddings, coloured by modality](/images/blog/embedding-space-visualization-study-fig1.png)

_PCA (linear), UMAP and t-SNE of the 59 pooled `xtiny` embeddings, coloured by acquisition modality. All three projections show the same modality-separated layout._

- **PCA**: first three components explain **0.301 + 0.249 + 0.149 = 0.699** of variance.
- **KMeans (k=5)**: silhouette **0.666**; cluster sizes {0:24, 1:6, 2:12, 3:8, 4:9}; **ARI(cluster, modality) = 1.000** — every cluster is exactly one modality.

![UMAP projection coloured by KMeans cluster (k=5)](/images/blog/embedding-space-visualization-study-fig2.png)

_The same UMAP layout coloured by unsupervised cluster — clusters coincide with modalities without ever seeing a label._

## Discussion

The headline number is **ARI = 1.000**: unsupervised KMeans recovers the five acquisition modalities perfectly, without ever seeing a modality label. Two readings are possible and both are true:

1. **The embedding genuinely encodes acquisition physics.** Sampling rate (1 Hz fMRI vs 200 Hz EEG), channel count, preprocessing chain and signal morphology all differ by modality — a model trained across them has every reason to separate them in embedding space.
2. **Our dataset cannot distinguish that from a trivial artefact.** Each modality contributes windows from a _single recording of a single task_ — modality, subject and task are perfectly confounded. The clusters may be "subject 1's fMRI" rather than "fMRI" in any general sense.

What the figure does _not_ show is within-modality structure: with 6–24 windows per modality, there is no statistical power to ask whether sleep stages, seizure vs baseline, or typing keys separate inside a modality. That is the honest next experiment — more recordings per modality, multiple subjects, and labels attached at window time (the `events` mechanism from the streaming work).

PCA's 0.699 cumulative variance in 3 components is consistent with a representation that is partly low-rank (shared neural dynamics) and partly high-rank (modality-specific detail) — exactly what a multi-device foundation model should produce.

## Limitations

- **n = 59 windows** from five single-recording studies — far too few for stable manifold estimates; UMAP/t-SNE layouts are seed-sensitive at this size.
- **Pooled mean embeddings discard token structure** — the figures show the centroid of each window's token cloud, not the tokens themselves.
- **Different acquisition physics per modality** — separation may reflect sampling rate, channel count or preprocessing rather than "semantic" embedding structure; the plot cannot distinguish those.
- **Visualisation ≠ validation** — cluster/modality agreement (ARI) is descriptive; no classifier was trained or tested here.

## Conclusion

UB `xtiny` pooled embeddings from five modalities form cleanly separable clusters — unsupervised KMeans matches modality labels with ARI 1.000 and silhouette 0.666 — but with one recording per modality the result demonstrates _modality encoding_, not _semantic generalisation_. Visualisation is a diagnostic, not evidence: the figures tell you the space is structured; only labelled multi-subject data can tell you what the structure means.

## Code and data availability

- Engine: `universal_brain_engine.analytics.embeddings` (`pca`, `umap`, `tsne`, `cluster`, `list_embeddings`) — Apache-2.0.
- Notebook: `packages/landing/notebooks/blog/methods/embedding-space-visualization.ipynb` (executed; outputs inline). Embeddings are the `work/` artefacts of the five modality study notebooks — all public or synthetic source data.
- Related: [one-model-five-modalities](/blog/one-model-five-modalities-study/) (the processors that produced these embeddings), [inside UB](/blog/inside-universal-brain-study/) (architecture), [data leakage](/blog/data-leakage-neuroscience-study/) (why visual structure is not validation).

## References

1. McInnes, L., Healy, J., & Melville, J. (2018). _UMAP: Uniform Manifold Approximation and Projection for Dimension Reduction._ arXiv:1802.03426.
2. Van der Maaten, L., & Hinton, G. (2008). _Visualizing data using t-SNE._ JMLR 9:2579–2605.
3. Hubert, L., & Arabie, P. (1985). _Comparing partitions._ J. Classification 2:193–218 — adjusted Rand index.

> **Runnable notebook.** `packages/landing/notebooks/blog/methods/embedding-space-visualization.ipynb` — requires the `universal-brain-flow` kernel and the `work/` artefacts from the five modality study notebooks (re-run those first, or the notebook skips gracefully).
