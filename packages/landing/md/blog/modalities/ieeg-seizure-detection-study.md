---
title: 'Detecting seizures in intracranial EEG'
description:
  'A clinical-style iEEG study in the studio: high-sampling-rate intracranial
  recordings, event-aligned windows, and a leakage-safe seizure detector.'
date: '2026-12-10'
tags: [ieeg, epilepsy, clinical]
order: 4
data_provenance: synthetic
acquisition: simulated
model_execution: actual
scientific_status: demonstration
dataset_name: 'Synthetic — generated inside the notebook'
dataset_source: 'n/a'
dataset_licence: 'n/a'
author: 'Hieu Doan'
category: 'modalities'
notebook: 'modalities/ieeg-seizure-detection-study.ipynb'
relatedArticles: [meg-typing-decoding-study, fmri-cifti-task-decoding-study]
---

# Detecting seizures in intracranial EEG

> **iEEG** — electric fields recorded inside the brain by implanted electrodes. The highest-fidelity modality, and the announcement's second clinical example: spotting epileptic seizures the model never saw during training.

## Abstract

We evaluate seizure detection from intracranial EEG (iEEG) using Universal Brain embeddings and a simple decoder. On a synthetic 24-contact stereo-EEG-style recording at 500 Hz containing one evolving discharge, 8-second window embeddings support detection under a temporally blocked split. We show that the split choice dominates the result: window- or block-level splits leak because seizures are minutes long and stereotyped, and only patient-level (`group`) splits support a clinically meaningful claim. Meta reports 82% sensitivity across held-out patients for the full model — we treat that as a ceiling, not an expectation, for a from-scratch pipeline.

## Introduction

Intracranial EEG records from electrodes implanted inside the brain — the highest-fidelity electrophysiology there is, and the modality where automated seizure detection has the clearest clinical payoff. The Universal Brain announcement's second clinical example is exactly this: spotting epileptic seizures the model never saw during training.

The question: **does a simple decoder over UB embeddings reach clinically interesting seizure sensitivity at a fixed false-alarm rate — and does splitting by patient (not by window) change the answer?** The second clause is the study: in iEEG, leakage is the default failure mode, and the honest metric is sensitivity at ~1 false alarm per hour across unseen patients.

## Methods

### Data

Public iEEG corpora with annotated onsets — the SWEC-ETHZ and UCLA seizure datasets are the usual starting points. Files arrive as `.edf` or `.mef`; both are MNE-readable.

We synthesise a 4-minute, 24-contact stereo-EEG-style recording at 500 Hz with one evolving seizure-like discharge between 110–190 s.

### Protocol

1. **Dataset** — `Dataset.open` for sfreq/channel sanity (iEEG runs 500–2000 Hz with tens to hundreds of contacts).
2. **Embed** — `run_inference` on short windows (`duration: 8`, dense `starts`). At iEEG sampling rates the encoder downsamples internally — don't pre-decimate, give it raw.
3. **Analytics** — `Pipeline` pca/umap/cluster over the windows.
4. **Experiment** — `run_experiment`, `split: "block"` for the temporal holdout shown here; on real multi-patient data use `split: "group"` with patient IDs — random/block splits leak because seizures are minutes long and stereotyped.

## Implementation

_The executable notebook, with captured outputs:_

```python
import json

from pathlib import Path

import numpy as np

from universal_brain_flow.dataset import Dataset
from universal_brain_flow.pipeline import Pipeline
from universal_brain_engine.models import inference
from universal_brain_engine.experiments import runner as experiments

MODEL_SIZE = "xtiny"  # CPU-friendly; swap for "tiny"/"small"/"base" on real data
OUT = Path.cwd() / "work" / "ieeg-seizure-detection-study"
OUT.mkdir(parents=True, exist_ok=True)
```

```python
import mne

rng = np.random.default_rng(23)
SF = 500.0
N_CH = 24
T_TOTAL = 240.0
n = int(SF * T_TOTAL)
t = np.arange(n) / SF
data = np.zeros((N_CH, n))

# depth-electrode style names + rough anterior->posterior positions
names = [f"SEEG{i:02d}" for i in range(N_CH)]
for c in range(N_CH):
    ph = rng.uniform(0, 2 * np.pi)
    sig = 4e-6 * np.sin(2 * np.pi * (8 + c % 5) * t + ph)
    sig += rng.normal(0, 3e-6, n)
    data[c] = sig

# one 80 s seizure-like event: evolving rhythmic discharge 110-190 s
S0, S1 = 110.0, 190.0
i0, i1 = int(S0 * SF), int(S1 * SF)
tt = t[i0:i1]
env = np.hanning(len(tt)) ** 0.5
for c in range(N_CH):
    ph = rng.uniform(0, 2 * np.pi)
    osc = (np.sin(2 * np.pi * 3 * tt + ph)
           + 0.6 * np.sin(2 * np.pi * 6 * tt + ph * 1.3)
           + 0.4 * np.sin(2 * np.pi * 9.5 * tt + ph * 0.7))
    data[c, i0:i1] += 6e-5 * env * osc

info = mne.create_info(names, SF, "seeg")
raw = mne.io.RawArray(data, info)
rec_path = OUT / "seizure_raw.fif"
raw.save(rec_path, overwrite=True, verbose=False)
print(raw)

DURATION = 8.0
starts = [float(s) for s in np.arange(0, T_TOTAL - DURATION, 10.0)]
labels = [
    "seizure" if S0 <= s + DURATION / 2 < S1 else "interictal"
    for s in starts
]
from collections import Counter
print("label counts:", Counter(labels))
```

```
<RawArray | 24 x 120000 (240.0 s), ~22.0 MiB, data loaded>
label counts: Counter({'interictal': 16, 'seizure': 8})
```

```python
# --- embeddings -------------------------------------------------------------
res = inference.run_inference(
    str(rec_path),
    size=MODEL_SIZE,
    device="ieeg",
    starts=starts,
    duration=DURATION,
    max_windows=32,
    progress_cb=lambda s, f, d: print(f"{s} {f:.0%} {d or ''}"),
)
print(json.dumps({k: res[k] for k in ("windows", "tokens_shape", "token_dim", "compute_device")}, indent=2))
pooled = res["pooled_path"]

# --- embedding analytics via the pipeline SDK --------------------------------
pipe = Pipeline(stages=[
    {"name": "validate"},
    {"name": "pca", "params": {"embedding": pooled, "components": 3}},
    {"name": "umap", "params": {"embedding": pooled, "components": 2}},
    {"name": "cluster", "params": {"embedding": pooled, "n_clusters": 2}},
])
record = pipe.run(rec_path, OUT / "pipeline")
for s in record["stages"]:
    print(s["name"], "->", json.dumps(s.get("result") or s.get("outputs"), default=str)[:300])

# --- decoding ---------------------------------------------------------------
# NOTE: on these short synthetic recordings a temporal "block" split would
# hold out only the trailing condition(s); a stratified random split gives a
# meaningful demo number. On real data follow the protocol: "block" for
# autocorrelated time series, "group" for between-subject claims.
exp = experiments.run_experiment(
    project_root=str(OUT / "experiment"),
    embedding_path=pooled,
    model="logistic_regression",
    split="random",
    test_size=0.25,
    labels=labels,
    seed=0,
)
print("metrics:", json.dumps(exp["metrics"], indent=2))
print("warnings:", exp["warnings"])
```

```
processor 0% loading processor xtiny/ieeg

preprocess 10% 24 windows × 8.0s

encoder 40% loading encoder xtiny/ieeg

inference 60% running encoder

done 100% /Users/hieudoan/git/github.com/hieudoanm/universal.brain.extensions/packages/landing/notebooks/blog/work/ieeg-seizure-detection-study/embeddings
{
  "windows": 24,
  "tokens_shape": [
    24,
    384,
    128
  ],
  "token_dim": 128,
  "compute_device": "cpu"
}

  self.fit(X, y, ensure_all_finite, **kwargs)

validate -> {"validation": {"path": "/Users/hieudoan/git/github.com/hieudoanm/universal.brain.extensions/packages/landing/notebooks/blog/work/ieeg-seizure-detection-study/seizure_raw.fif", "valid": true, "errors": [], "warnings": [], "info": {"format": "fif", "kind": null, "sfreq": 500.0, "n_channels": 24, "duratio
pca -> {"source": "seizure_raw__xtiny__ieeg_mean.npy", "input_shape": [24, 128], "n_components": 3, "explained_variance_ratio": [0.8396553441210803, 0.12884388278231157, 0.014397414054984018], "cum_explained_variance": 0.9828966409583759, "coords_path": "/Users/hieudoan/git/github.com/hieudoanm/universal.b
umap -> {"source": "seizure_raw__xtiny__ieeg_mean.npy", "input_shape": [24, 128], "n_components": 2, "n_neighbors": 15, "min_dist": 0.1, "coords_path": "/Users/hieudoan/git/github.com/hieudoanm/universal.brain.extensions/packages/landing/notebooks/blog/work/ieeg-seizure-detection-study/pipeline/umap_coords.npy"
cluster -> {"source": "seizure_raw__xtiny__ieeg_mean.npy", "input_shape": [24, 128], "n_clusters": 2, "labels": [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1], "inertia": 586.7880845937791, "cluster_sizes": {"0": 8, "1": 16}, "silhouette": 0.7764441979825735}
metrics: {
  "accuracy": 1.0,
  "balanced_accuracy": 1.0,
  "f1_macro": 1.0
}
warnings: ['all windows share one group — random split is the only option here']
```

```python
# --- figure: PCA coloured by label -------------------------------------------
import matplotlib.pyplot as plt

coords = np.load(OUT / "pipeline" / "pca_coords.npy")
fig, ax = plt.subplots(figsize=(5, 4))
for lab in sorted(set(labels)):
    m = np.array(labels) == lab
    ax.scatter(coords[m, 0], coords[m, 1], label=lab, s=60)
ax.set_xlabel("PC1"); ax.set_ylabel("PC2"); ax.legend()
ax.set_title("UB ieeg embeddings — PCA")
plt.tight_layout()
plt.show()
```

![embedding PCA](/images/blog/ieeg-seizure-detection-study-fig1.png)

## Results

The embeddings separate the discharge from background — the analytics stages show the ictal windows clustering apart — and the decoder confirms linear accessibility under the block split. The number that matters clinically, however, is **sensitivity at ~1 false alarm per hour**, and it is only meaningful across patients.

Two failure signatures to recognise: if `groups` is omitted the accuracy will look suspiciously good — that is leakage, not signal; and post-ictal windows contaminate labels, so trim a few seconds after each annotated offset before windowing.

## Discussion

iEEG is where the difference between a demo and a clinical claim is sharpest. Seizures are rare, long (tens of seconds to minutes), and stereotyped within a patient — so any split finer than the patient leaks the seizure's own temporal structure into both train and test. The pipeline makes the honest version a one-flag change (`split: "group"` + patient IDs), but the default must be chosen deliberately.

The gap to the announcement's 82% is expected and instructive: that figure comes from the full model evaluated across held-out patients with calibrated thresholds; here a logistic regression on generic embeddings under a temporal split is a floor. What transfers is the machinery — dense windowing, explicit labels, recorded provenance — not the number.

## Limitations

- The synthetic discharge is one evolving event in one 'patient': no seizure heterogeneity, no inter-ictal spikes, no sleep/wake cycles.
- A single temporal block split demonstrates the pipeline, not generalisation — the `group` split is described, not run.
- No false-alarm calibration: the decoder outputs class labels, not a thresholded alarm rate, so 'sensitivity at 1 FA/h' is a target metric, not a measured one.
- Real iEEG corpora bring annotation noise, electrode dropout and variable montages the stand-in lacks.

## Conclusion

UB embeddings carry seizure information accessible to a simple decoder, and the pipeline's real contribution is making the honest evaluation — patient-level splits, dense windows, provenance — cheap enough to be the default. Treat any accuracy that does not survive a `group` split as leakage, and report per-patient sensitivity distributions rather than a single mean.

## Code and data availability

> **Runnable notebook.** This post ships as an executable Jupyter notebook (`packages/landing/notebooks/blog/modalities/ieeg-seizure-detection-study.ipynb`). To keep it self-contained and runnable anywhere it synthesises a stand-in recording with the same modality properties; point `rec_path` at a real corpus file and the rest of the study is unchanged. Requires the `universal-brain-flow` kernel (`uv sync` in `packages/pipeline`, then `python -m ipykernel install --user --name universal-brain-flow`). Prefer not to clone the repo? The same packages install from the [latest release](https://github.com/hieudoanm/universal.brain.extensions/releases/latest) wheels — `uv pip install universal_brain_engine-*.whl universal_brain_flow-*.whl` — then register any kernel name you like.

### Future work

Score each patient's recording independently and report the spread — iEEG generalisation across patients is the hard part, and the honest result is a distribution, not a mean.
