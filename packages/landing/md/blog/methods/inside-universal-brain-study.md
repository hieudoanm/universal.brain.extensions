---
title: 'Inside Universal Brain: from neural recordings to foundation-model embeddings'
description:
  'What the Universal Brain Model actually receives and returns — verified
  tensor shapes on a real EEG window, the processor/encoder contract, and how
  UBX drives the same path for files and live streams.'
date: '2026-12-10'
author: 'Hieu Doan'
category: 'methods'
tags: [eeg, architecture, embeddings, reproducibility]
order: 9
data_provenance: real
acquisition: file-based
model_execution: actual
scientific_status: methodological
dataset_name: 'EEG Motor Movement/Imagery Dataset (EEGMMIDB)'
dataset_source: 'https://physionet.org/content/eegmmidb/'
dataset_licence: 'ODC-By 1.0'
notebook: 'methods/inside-universal-brain.ipynb'
relatedArticles:
  [
    eeg-first-embedding-study,
    universal-brain-extensions,
    live-eeg-streaming-study,
    embedding-space-visualization-study,
    representational-similarity-study,
  ]
---

# Inside Universal Brain: from neural recordings to foundation-model embeddings

> **Universal Brain Model** — Meta's masked-autoencoder foundation model for human brain recordings, covering EEG, MEG, iEEG, fMRI and fNIRS in a single architecture (Banville et al., 2026).

## Abstract

The Universal Brain Model encodes five recording modalities through one ViT-style transformer. We inspect the released `xtiny` checkpoint and its processor directly: the neuralset tokenizer that turns a recording into `(windows, channels, samples)` plus per-channel spatial features, the patchification into space × time tokens, and the encoder forward pass that yields `(windows, tokens, dim)` embeddings. We verify every tensor shape on a real 64-channel EEG recording and map each stage onto the UBX code path (`StreamChunk` → `StreamWindower` → `infer_chunk`) that the Studio app and `ubflow` CLI use.

## Introduction

Foundation models are usually described at the level of "recording in, embedding out". For neuroscience that gloss hides the interesting part: _how_ five physically different signals — scalp potentials, magnetic fields, intracranial contacts, hemodynamic responses, optical density — are cut into a common token grid a single transformer can read.

This post follows one EEG window through the whole stack and verifies the contract at each boundary. The upstream model is `facebookresearch/universal-brain` (code MIT); the weights are CC BY-NC 4.0. UBX (`universal.brain.extensions`) is an Apache-2.0 orchestration layer — it does not modify the model, it makes it runnable on files and streams.

<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 300" font-family="Inter, system-ui, sans-serif">
  <defs>
    <marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M0,0 L10,5 L0,10 z" fill="#64748b"/>
    </marker>
  </defs>
  <rect width="760" height="300" fill="#ffffff"/>

  <!-- inputs -->
  <g font-size="12" fill="#334155">
    <rect x="16" y="30" width="120" height="34" rx="6" fill="#eff6ff" stroke="#93c5fd"/>
    <text x="76" y="51" text-anchor="middle">EEG · MEG · iEEG</text>
    <rect x="16" y="72" width="120" height="34" rx="6" fill="#eff6ff" stroke="#93c5fd"/>
    <text x="76" y="93" text-anchor="middle">fMRI · fNIRS</text>
    <text x="76" y="122" text-anchor="middle" font-size="10" fill="#64748b">recordings</text>
  </g>
  <line x1="136" y1="80" x2="176" y2="80" stroke="#64748b" stroke-width="1.5" marker-end="url(#arr)"/>

  <!-- processor -->
  <rect x="180" y="30" width="180" height="100" rx="8" fill="#f8fafc" stroke="#334155" stroke-width="1.5"/>
  <text x="270" y="52" text-anchor="middle" font-size="13" font-weight="600" fill="#0f172a">Processor</text>
  <text x="270" y="70" text-anchor="middle" font-size="10.5" fill="#475569">neuralset tokenizer</text>
  <text x="270" y="86" text-anchor="middle" font-size="10.5" fill="#475569">resample → filter → scale</text>
  <text x="270" y="102" text-anchor="middle" font-size="10.5" fill="#475569">per modality spec</text>
  <text x="270" y="120" text-anchor="middle" font-size="10" fill="#0064e0">same as pretraining</text>
  <line x1="360" y1="80" x2="400" y2="80" stroke="#64748b" stroke-width="1.5" marker-end="url(#arr)"/>

  <!-- tensors -->
  <g font-size="10.5" fill="#334155">
    <rect x="404" y="30" width="160" height="30" rx="5" fill="#f0fdf4" stroke="#86efac"/>
    <text x="484" y="49" text-anchor="middle">x (win, ch, samples)</text>
    <rect x="404" y="66" width="160" height="30" rx="5" fill="#f0fdf4" stroke="#86efac"/>
    <text x="484" y="85" text-anchor="middle">channel_positions</text>
    <text x="484" y="112" text-anchor="middle" font-size="10" fill="#64748b">encoder kwargs</text>
  </g>
  <line x1="564" y1="80" x2="604" y2="80" stroke="#64748b" stroke-width="1.5" marker-end="url(#arr)"/>

  <!-- encoder -->
  <rect x="608" y="30" width="136" height="100" rx="8" fill="#eff6ff" stroke="#2563eb" stroke-width="1.5"/>
  <text x="676" y="52" text-anchor="middle" font-size="13" font-weight="600" fill="#1e3a8a">Encoder</text>
  <text x="676" y="70" text-anchor="middle" font-size="10.5" fill="#1e40af">ViT · space × time</text>
  <text x="676" y="86" text-anchor="middle" font-size="10.5" fill="#1e40af">xtiny → base</text>
  <text x="676" y="102" text-anchor="middle" font-size="10" fill="#64748b">masked-autoencoder</text>
  <text x="676" y="120" text-anchor="middle" font-size="10" fill="#64748b">pretrained</text>
  <line x1="676" y1="130" x2="676" y2="160" stroke="#64748b" stroke-width="1.5" marker-end="url(#arr)"/>

  <!-- outputs -->
  <g font-size="10.5" fill="#334155">
    <rect x="608" y="164" width="136" height="30" rx="5" fill="#fdf4ff" stroke="#d8b4fe"/>
    <text x="676" y="183" text-anchor="middle">tokens (w, tok, dim)</text>
    <rect x="608" y="200" width="136" height="30" rx="5" fill="#fdf4ff" stroke="#d8b4fe"/>
    <text x="676" y="219" text-anchor="middle">pooled embedding (dim,)</text>
    <text x="676" y="248" text-anchor="middle" font-size="10" fill="#64748b">mean over tokens (UBX)</text>
  </g>

  <!-- bottom note -->

<text x="16" y="270" font-size="10.5" fill="#64748b">UBX path: StreamChunk → StreamWindower (8 s windows) → infer_chunk → processor → encoder → tokens + pooled</text>
<text x="16" y="288" font-size="10" fill="#94a3b8">code: Meta universal-brain (MIT) · weights CC BY-NC 4.0 · UBX Apache-2.0</text>
</svg>

_Figure 1 — the two halves of the model. The processor (neuralset tokenizer) converts any supported recording into encoder kwargs; the encoder is a ViT over space × time patches. UBX sits at the input side, producing the same `mne.io.Raw`-compatible windows for files and live streams._

## Methods

### The two halves

The model has two separable parts:

- **Processor** (`universal_brain.Processor`, built from the model's neuralset tokenizer): turns a recording file or `mne.io.Raw` into encoder kwargs — `x` (windows, channels, samples) and `channel_positions` (windows, channels, features) — applying the same preprocessing used in pretraining (resampling, filtering, scaling).
- **Encoder** (`universal_brain.load_encoder`): a ViT-style transformer over space × time patches, released in four sizes (`xtiny`…`base`).

### Verified input spec (from the upstream README + tokenizer config)

|                     | EEG                                   |
| ------------------- | ------------------------------------- |
| Sampling            | 200 Hz (resampled if needed)          |
| Filters             | band-pass 0.1–75 Hz, notch 50 & 60 Hz |
| Scaling             | robust per channel, clipped ±20       |
| Window              | 8 s                                   |
| One token           | 0.5 s of one channel                  |
| Channel description | 3D position in MNI305, metres         |

### Data

Same recording as the [first-embedding tutorial](/blog/eeg-first-embedding-study/): S001R01.edf, EEG Motor Movement/Imagery (PhysioNet, ODC-By 1.0) — 64 channels, 160 Hz, ~61 s.

## Results

Measured on the real `xtiny` checkpoint with the S001R01 EEG window at t = 8–16 s:

```
processor inputs :
  x                  (1, 64, 1600)   float32   # 8 s @ 200 Hz, 64 channels
  channel_positions  (1, 64, 3)      float32   # MNI305 xyz per channel

encoder output :
  tokens             (1, 1024, 128)  float32   # 64 ch × 16 time patches × 128-d
  pooled (UBX mean)  (1, 128)        float32
```

Extractor inspection confirms the documented spec: `EegExtractor`, band-pass 0.1–75 Hz FIR, notch 50 & 60 Hz, `RobustScaler`. The processor resampled our 160 Hz EDF to 200 Hz (`x` last dim = 1600 samples for 8 s) and attached a 3-D MNI305 position per channel.

Encoder parameter count measured in-process: **1.82M** (`encoder.parameters()`); the model card lists 1.6M encoder / 46M with input projection — the difference is what each count includes, both are "xtiny".

Three properties worth stating plainly:

1. **Resampling is the processor's job.** Our 160 Hz EDF enters `x` at 200 Hz / 1600 samples — the tokenizer handles it; callers never resample.
2. **Tokens are space × time.** 1024 = 64 channels × 16 half-second patches. The transformer attends across _both_ axes — a token knows its channel's anatomy (via `channel_positions`) and its moment in the window.
3. **Pooled is UBX's choice, not the model's.** `infer_chunk` mean-pools over the token axis; the upstream eval harness offers attentive pooling variants. Mean-pooling is the documented, reproducible default.

The released family (encoder only, weights CC BY-NC 4.0):

| size  | params (card) | dim | depth | heads |
| ----- | ------------- | --- | ----- | ----- |
| xtiny | 1.6M          | 128 | 6     | 2     |
| tiny  | 5.3M          | 192 | 12    | 3     |
| small | 21M           | 384 | 12    | 6     |
| base  | 85M           | 768 | 12    | 12    |

Pretraining: masked-autoencoder reconstruction of brain tokens plus stimulus-feature prediction (Llama-3.2-3B text, w2v-BERT-2.0 speech, DINOv2 vision) over ~113k hours across the five devices; upstream reports first place on every device of the 74-task NeuralBench — _their_ benchmark, quoted, not re-verified here.

## Discussion

The architecture explains several things UBX had to respect:

- **Why windows are 8 s.** That is the pretrained context length for EEG/MEG/iEEG (16 s for fMRI/fNIRS); shorter windows lose the low-frequency content the 0.1 Hz highpass implies, longer ones exceed the position-embedding range the tokenizer was trained on.
- **Why channel order is free.** `channel_order: per_recording` in the tokenizer plus explicit `channel_positions` means a 64-channel BioSemi montage and a 64-channel Brain Products montage both work — the model reads anatomy, not channel labels.
- **Why fMRI/fNIRS can't stream.** Their processors need file paths (CIFTI/NIfTI, SNIRF) — the encoder contract is the same, the _input_ contract is not. UBX rejects them in `infer_chunk` rather than silently degrading.

On the UBX side, nothing here is reimplemented: `StreamWindower` produces `StreamChunk`s, `infer_chunk` builds an `mne.io.RawArray`, calls `processor(...)`, then `encoder(**inputs)`, and returns tokens + mean-pooled embeddings with a latency breakdown. The streaming and file paths converge at exactly the boundary described above — see the [live-streaming post](/blog/live-eeg-streaming-study/) for that path under faults.

## Limitations

- **Checkpoint v0.1 caveat.** The released weights were trained on a subset of the pretraining studies; upstream notes updated checkpoints are coming. Treat embeddings as a strong general representation, not a finished product.
- **We inspected `xtiny` only.** Larger sizes share the architecture (verified via `model_sizes.yaml`) but we did not run them — latency and memory grow roughly with depth × width.
- **Benchmark claims are upstream's.** NeuralBench results are quoted from the model card/paper; UBX has not reproduced them.
- **Licences differ by layer.** UBX code Apache-2.0; `universal-brain` code MIT; **weights CC BY-NC 4.0** — non-commercial only. Do not infer commercial rights from the open-source implementation.

## Conclusion

"Recording → embedding" decomposes cleanly into processor (recording → `(x, channel_positions)`) and encoder (tokens → transformer → embeddings). The tensor contract is small enough to verify by hand — which is exactly what this post did — and UBX's contribution is making that contract reachable from files, streams, and a desktop app without changing the model.

## Code and data availability

- Upstream: `facebookresearch/universal-brain` (code MIT), weights `facebook/universal-brain-*` on Hugging Face (CC BY-NC 4.0).
- UBX path: `universal_brain_engine.models.stream.infer_chunk` → `universal_brain.Processor.__call__` → `load_encoder` — Apache-2.0.
- Notebook: `packages/landing/notebooks/blog/methods/inside-universal-brain.ipynb` (executed; outputs inline).
- Recording: S001R01.edf, EEG Motor Movement/Imagery (ODC-By 1.0).

## References

1. Banville, H., d'Ascoli, S., Dahan, S., et al. (2026). _Universal Brain Model: A unified architecture to scale with human brain activity._ Meta. Paper: https://github.com/facebookresearch/universal-brain/blob/main/paper/universal_brain_model.pdf — code https://github.com/facebookresearch/universal-brain (MIT), weights https://huggingface.co/facebook/universal-brain-base (CC BY-NC 4.0).
2. Goldberger, A. L., et al. (2000). _PhysioNet: Components of a new research resource for complex physiologic signals._ Circulation 101(23):e215–e220. EEG Motor Movement/Imagery dataset, ODC-By 1.0: https://physionet.org/content/eegmmidb/1.0.0/
3. Gramfort, A., et al. (2013). _MEG and EEG data analysis with MNE-Python._ Frontiers in Neuroscience 7:267. https://doi.org/10.3389/fnins.2013.00267

> **Runnable notebook.** `packages/landing/notebooks/blog/methods/inside-universal-brain.ipynb` — requires the `universal-brain-flow` kernel (`uv sync` in `packages/pipeline`, then `python -m ipykernel install --user --name universal-brain-flow`).
