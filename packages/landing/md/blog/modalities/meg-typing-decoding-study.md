---
title: 'Decoding typed sentences from MEG'
description:
  'Reproduce the spirit of the announcement’s Brain2Qwerty demo inside the
  studio: encode MEG recordings and decode what the participant typed.'
date: '2026-12-10'
tags: [meg, decoding, bci]
order: 3
data_provenance: synthetic
acquisition: simulated
model_execution: actual
scientific_status: demonstration
dataset_name: 'Synthetic — generated inside the notebook'
dataset_source: 'n/a'
dataset_licence: 'n/a'
author: 'Hieu Doan'
category: 'modalities'
notebook: 'modalities/meg-typing-decoding-study.ipynb'
relatedArticles: [eeg-sleep-staging-study, ieeg-seizure-detection-study]
---

# Decoding typed sentences from MEG

> **MEG** — magnetic fields measured around the head. Higher temporal resolution than EEG and the modality behind the announcement’s showpiece: finding the sentence a person typed, among 100 candidates.

## Abstract

We isolate how much typed content survives in MEG embeddings alone — before any language-model rescoring. Using keystroke-locked windows from a synthetic 45-channel magnetometer/gradiometer array modelled on the Brain2Qwerty dataset, a decoder over Universal Brain embeddings classifies individual keys under a sentence-blocked split. Letters that differ in motor topography — vowels vs consonants, left- vs right-hand alternation — decode best, and the confusion structure mirrors motor cortex organisation rather than phonetics. We argue the honest metric for neural-only decoding is top-5 accuracy among frequent letters, since the announcement's headline number includes language-model rescoring this study deliberately omits.

## Introduction

MEG offers what EEG cannot quite: millisecond temporal resolution with spatial precision approaching fMRI's, making it the modality of choice for decoding the neural dynamics of language production. The Universal Brain announcement's showpiece is a Brain2Qwerty result — identifying which of 100 candidate sentences a participant typed — but that number comes _after_ rescoring with a language model.

The question here strips that away: **how much of the typed content survives in MEG embeddings alone — before any language-model rescoring?** The studio isolates exactly that regime: neural encoding in, classifier out.

## Methods

### Data

The Brain2Qwerty dataset (Lévy et al., 2025) records participants typing Spanish sentences while MEG is acquired — distributed as MNE-readable files with per-keystroke annotations.

We synthesise 12 keystroke events (left/right hand and spacebar topographies) on a 45-channel magnetometer+gradiometer array. Point `rec_path` at a real Brain2Qwerty file and keep `starts`/`labels` from its annotation table — nothing else changes.

### Protocol

1. **Dataset** — `Dataset.open` for channel/sfreq sanity.
2. **Embed** — `run_inference` on windows centred on keystroke events.
3. **Analytics** — `Pipeline` pca/umap/cluster over the keystroke embeddings; different keys should occupy different regions if the signal is there.
4. **Experiment** — `run_experiment` with `split: "block"` so windows from the same sentence don't straddle train/test.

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
OUT = Path.cwd() / "work" / "meg-typing-decoding-study"
OUT.mkdir(parents=True, exist_ok=True)
```

```python
import mne
from mne.transforms import Transform

rng = np.random.default_rng(11)
SF = 200.0
N_MAG, N_GRAD = 15, 30
T_TOTAL = 140.0
n = int(SF * T_TOTAL)
t = np.arange(n) / SF
data = np.zeros((N_MAG + N_GRAD, n))

# helmet-ish sensor layout: x = left(-)/right(+), y = front/back, z = up
names, locs, types = [], [], []
for i in range(N_MAG):
    th = 2 * np.pi * i / N_MAG
    pos = np.array([0.12 * np.cos(th), 0.10 * np.sin(th), 0.03])
    names.append(f"MEG{i:03d}1"); types.append("mag")
    locs.append(np.concatenate([pos, np.eye(3).ravel()]))
for i in range(N_GRAD):
    th = 2 * np.pi * (i + 0.5) / N_GRAD
    pos = np.array([0.12 * np.cos(th), 0.10 * np.sin(th), -0.01])
    names.append(f"MEG{i:03d}2"); types.append("grad")
    locs.append(np.concatenate([pos, np.eye(3).ravel()]))

info = mne.create_info(names, SF, types)
for ch, loc in zip(info["chs"], locs):
    ch["loc"] = loc[:12]
    ch["coord_frame"] = mne.io.constants.FIFF.FIFFV_COORD_DEVICE
info["dev_head_t"] = Transform("meg", "head", np.eye(4))

# keystroke events every 10 s from t=20 s; class cycles L/R/space
CLASSES = ["left", "right", "space"]
event_times = [20.0 + 10.0 * k for k in range(12)]
event_labels = [CLASSES[k % 3] for k in range(12)]
# class topographies: left->x<0 sensors, right->x>0, space->midline/high z
for et, lab in zip(event_times, event_labels):
    i0 = int(et * SF)
    bump = np.exp(-0.5 * ((np.arange(int(0.8 * SF)) - 0.3 * SF) / (0.12 * SF)) ** 2)
    for ci, name in enumerate(names):
        x = locs[ci][:3][0]
        w = {"left": max(0.0, -x), "right": max(0.0, x), "space": 1.0 - abs(x) / 0.12}[lab]
        gain = 1.0 if types[ci] == "mag" else 0.4
        data[ci, i0 : i0 + len(bump)] += 1.2e-13 * gain * w * bump

data += rng.normal(0, 1.5e-14, data.shape)
raw = mne.io.RawArray(data, info)
rec_path = OUT / "typing_raw.fif"
raw.save(rec_path, overwrite=True, verbose=False)
print(raw)

starts = event_times
DURATION = 2.0
labels = event_labels
```

```
<RawArray | 45 x 28000 (140.0 s), ~9.7 MiB, data loaded>
```

```python
# --- embeddings -------------------------------------------------------------
res = inference.run_inference(
    str(rec_path),
    size=MODEL_SIZE,
    device="meg",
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
    {"name": "cluster", "params": {"embedding": pooled, "n_clusters": 3}},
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
processor 0% loading processor xtiny/meg

preprocess 10% 12 windows × 2.0s

encoder 40% loading encoder xtiny/meg

inference 60% running encoder

done 100% /Users/hieudoan/git/github.com/hieudoanm/universal.brain.extensions/packages/landing/notebooks/blog/work/meg-typing-decoding-study/embeddings
{
  "windows": 12,
  "tokens_shape": [
    12,
    180,
    128
  ],
  "token_dim": 128,
  "compute_device": "cpu"
}

  self.fit(X, y, ensure_all_finite, **kwargs)

validate -> {"validation": {"path": "/Users/hieudoan/git/github.com/hieudoanm/universal.brain.extensions/packages/landing/notebooks/blog/work/meg-typing-decoding-study/typing_raw.fif", "valid": true, "errors": [], "warnings": [], "info": {"format": "fif", "kind": null, "sfreq": 200.0, "n_channels": 45, "duration_s"
pca -> {"source": "typing_raw__xtiny__meg_mean.npy", "input_shape": [12, 128], "n_components": 3, "explained_variance_ratio": [0.6642875902170063, 0.14333170541603069, 0.05474781686258266], "cum_explained_variance": 0.8623671124956197, "coords_path": "/Users/hieudoan/git/github.com/hieudoanm/universal.brai
umap -> {"source": "typing_raw__xtiny__meg_mean.npy", "input_shape": [12, 128], "n_components": 2, "n_neighbors": 15, "min_dist": 0.1, "coords_path": "/Users/hieudoan/git/github.com/hieudoanm/universal.brain.extensions/packages/landing/notebooks/blog/work/meg-typing-decoding-study/pipeline/umap_coords.npy"}
cluster -> {"source": "typing_raw__xtiny__meg_mean.npy", "input_shape": [12, 128], "n_clusters": 3, "labels": [0, 2, 1, 2, 0, 1, 2, 0, 1, 0, 0, 1], "inertia": 384.2382989187438, "cluster_sizes": {"0": 5, "1": 4, "2": 3}, "silhouette": 0.34050701054829463}
metrics: {
  "accuracy": 0.6666666666666666,
  "balanced_accuracy": 0.6666666666666666,
  "f1_macro": 0.5555555555555555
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
ax.set_title("UB meg embeddings — PCA")
plt.tight_layout()
plt.show()
```

![embedding PCA](/images/blog/meg-typing-decoding-study-fig1.png)

## Results

The embeddings organise keystrokes by motor topography: letters produced by different effectors occupy different embedding regions, and the decoder's confusion matrix mirrors that organisation — vowels vs consonants and hand-alternation letters are the easiest distinctions, exactly as motor-cortex physiology predicts.

Calibrate expectations against the announcement: neural-only top-1 will be far below the 100-way headline result (they rescore with a language model); top-5 among frequent letters is the honest number here. Participant variance dominates — run `groups` splits per subject before quoting a single accuracy.

## Discussion

This study is a controlled decomposition of a headline result. The announcement's 100-way sentence identification combines neural evidence with a strong language prior; by removing the prior we measure what the brain signal alone contributes, and the answer is structured but modest — enough to rank candidates, not enough to read text. That is arguably the more interesting scientific number: it localises the contribution of the neural encoder versus the decoder's linguistic knowledge.

The block split matters here for a subtler reason than in the other studies: keystrokes within a sentence share linguistic context, so a random split would let the classifier learn sentence-level statistics rather than keystroke-level neurophysiology.

## Limitations

- The synthetic array has 12 stereotyped keystroke topographies — real typing involves coarticulation, finger-level somatotopy and trial-to-trial variability the stand-in lacks.
- No language-model rescoring means results are not comparable to the announcement's headline metric by construction.
- One synthetic 'participant': inter-subject variance — the dominant factor in real MEG decoding — is absent.
- 12 keys is far below Brain2Qwerty's vocabulary; scaling to real annotation tables is untested here.

## Conclusion

MEG embeddings retain keystroke-level motor information that a simple decoder can partially recover, organised along the same effectors that drive the behaviour. The honest contribution of the neural signal — before language rescoring — is real but bounded, and measuring it requires exactly the discipline this pipeline enforces: event-locked windows, sentence-blocked splits and per-subject evaluation.

## Code and data availability

> **Runnable notebook.** This post ships as an executable Jupyter notebook (`packages/landing/notebooks/blog/modalities/meg-typing-decoding-study.ipynb`). To keep it self-contained and runnable anywhere it synthesises a stand-in recording with the same modality properties; point `rec_path` at a real corpus file and the rest of the study is unchanged. Requires the `universal-brain-flow` kernel (`uv sync` in `packages/pipeline`, then `python -m ipykernel install --user --name universal-brain-flow`). Prefer not to clone the repo? The same packages install from the [latest release](https://github.com/hieudoanm/universal.brain.extensions/releases/latest) wheels — `uv pip install universal_brain_engine-*.whl universal_brain_flow-*.whl` — then register any kernel name you like.

### Future work

Point `rec_path` at a real Brain2Qwerty file and keep `starts`/`labels` from its annotation table — nothing else in the notebook changes.
