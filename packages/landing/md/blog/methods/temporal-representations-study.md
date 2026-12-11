---
title: 'How Universal Brain embeddings respond to simulated temporal changes'
description:
  'Do successive-window UB embeddings preserve time? Measured velocities,
  9x transition spikes at condition boundaries, and 2x jitter at 4 s vs 8 s
  windows — on real artefacts from the streaming and EEG studies.'
date: '2026-12-10'
author: 'Hieu Doan'
category: 'methods'
tags: [embeddings, temporal, streaming, interpretability]
order: 15
data_provenance: mixed
acquisition: simulated
model_execution: actual
scientific_status: demonstration
dataset_name: 'EEG Motor Movement/Imagery Dataset (EEGMMIDB)'
dataset_source: 'https://physionet.org/content/eegmmidb/'
dataset_licence: 'ODC-By 1.0'
notebook: 'methods/temporal-representations.ipynb'
relatedArticles:
  [
    live-eeg-streaming-study,
    eeg-first-embedding-study,
    representational-similarity-study,
  ]
---

# How Universal Brain embeddings respond to simulated temporal changes

> **Embedding velocity** — 1 − cosine similarity between consecutive window embeddings; how far the representation moves per unit time. **Transition response** — the velocity change when the underlying neural state changes.

## Abstract

We ask how UB's 128-d pooled embeddings respond to controlled temporal changes — a simulated stream with known condition blocks plus a window-size comparison on one real recording. The transitions are stimulus boundaries, not verified neural-state changes; claims are limited to model responsiveness. On the saved live-stream embeddings (43 windows, 2 s, simulated LSL with an injected gap) and a window-size comparison on real EEG, we find: embeddings are smooth within stable states (velocity ≈ 0.016), spike ~9× at condition transitions (0.150), and are ~2× jitterier at 4 s than at the model's native 8 s context. Temporal state identity and transition timing are preserved; fine-grained dynamics are compressed away.

## Introduction

A foundation model ingests time-series windows and outputs a fixed vector — but does the output _know_ about time? Two failure modes matter: embeddings that flicker randomly between identical inputs (no temporal coherence → unusable for tracking), and embeddings that are static (no sensitivity to state changes → useless for decoding). This article measures both, plus how window duration trades responsiveness against stability.

## Methods

- **Stream trajectory**: `live_stream__xtiny__eeg_mean.npy` — 43 pooled embeddings from the simulated LSL pipeline (2 s windows, 1 s hop). Ground-truth 12 s condition blocks (10 Hz vs 20 Hz dominant rhythm); one injected 3 s gap excluded from neighbour pairs.
- **Transition response**: mean velocity for window pairs crossing block boundaries vs within-block pairs; per-window margin to own vs other block centroid.
- **Window-size sensitivity**: `xtiny` embeddings of real EEGMMIDB S001R01 at 4 s vs 8 s windows — mean successive-window cosine distance.

## Results

![Embedding velocity and block-margin over the stream](/images/blog/temporal-representations-study-fig1.png)

_Top: successive-window embedding distance across the stream — spikes at the 12 s condition boundaries (dashed), gap shaded. Bottom: margin to own-block vs other-block centroid — consistently negative._

- 41 neighbour pairs: mean velocity **0.0227 ± 0.0376**.
- Boundary-crossing pairs (n=2): **0.1502** vs within-block **0.0162** — ~9×.
- Mean margin **−0.283**: windows sit closer to their own block's centroid.
- Window size (real EEG): 4 s → **0.0513 ± 0.0223**; 8 s → **0.0266 ± 0.0076** successive cosine distance.

## Discussion

1. **Smooth within simulated conditions, responsive at stimulus boundaries.** Within a stable block consecutive embeddings barely move (≈0.016); at boundaries velocity jumps ~9×. The representation is temporally coherent — exactly what online decoding needs.
2. **Condition identity survives compression.** Every window is nearer its own block's centroid (margin −0.28) — the 128-d vector retains which-condition information without any trained decoder.
3. **Window duration is a smoothing knob.** 4 s windows are ~2× jitterier than 8 s on real EEG — quantifying why the model's native context length matters for streaming use.
4. **What is lost**: pooled vectors keep _state identity_ and _transition timing_, not fine-grained within-state dynamics — token-level structure (see the RSA article) carries what the mean discards.

> **Preprocessing caveat (audit M4).** The UB EEG extractor applies a 0.1–75 Hz FIR bandpass plus 50/60 Hz notch. The 0.1 Hz highpass FIR needs ~33 s of contiguous signal — **every windowed inference here (<33 s) runs with the highpass dropped** (`on_filter_too_long="drop"`), and windows under ~7 s additionally distort the notch FIR. Windowed embeddings therefore differ from file-mode inference, which sees ≥33 s segments. Treat windowed results as the streaming code path, not identical to file inference.

## Limitations

- **Simulated stream** for the trajectory — real model outputs on synthetic input; "transitions" are stimulus boundaries, not neural events. The 4 s window-size comparison additionally runs under notch-filter edge distortion (see preprocessing caveat), so its velocity difference may partly reflect filtering, not representation.
- **Single real recording** for the window-size comparison.
- **Pooled embeddings only**; **xtiny only**; **stimulus boundaries ≠ verified neural transitions**.

## Conclusion

UB embeddings respond to temporal structure in measurable ways: smooth within stable simulated conditions, sharply responsive at stimulus boundaries, and more jittery at 4 s than 8 s windows — with the caveat that the trajectory evidence is synthetic and the window-size comparison is confounded by filtering. Compression loses fine dynamics, not condition identity — on this evidence.

## Code and data availability

- Notebook: `packages/landing/notebooks/blog/methods/temporal-representations.ipynb` (executed; outputs inline). Inputs: `work/live-eeg-streaming-study/` embeddings + `work/eeg-first-embedding/S001R01.edf` (ODC-By).
- Related: [live-streaming](/blog/live-eeg-streaming-study/) (the pipeline that produced the embeddings), [first embedding](/blog/eeg-first-embedding-study/) (the real recording), [RSA](/blog/representational-similarity-study/) (token-level geometry).

## References

1. Kriegeskorte, N., et al. (2008). _Representational similarity analysis._ Front. Syst. Neurosci. 2:4.
2. Banville, H., et al. (2026). _Universal Brain Model_ — upstream model description (see inside-UB article for the verified citation).

> **Runnable notebook.** `packages/landing/notebooks/blog/methods/temporal-representations.ipynb` — requires the `universal-brain-flow` kernel and the `work/` artefacts of the streaming + first-embedding studies.
