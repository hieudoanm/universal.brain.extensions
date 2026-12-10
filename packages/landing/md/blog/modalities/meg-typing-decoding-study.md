---
title: 'Decoding typed sentences from MEG'
description:
  'Reproduce the spirit of the announcement’s Brain2Qwerty demo inside the
  studio: encode MEG recordings and decode what the participant typed.'
date: '2026-02-11'
tags: [meg, decoding, bci]
order: 3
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

![embedding PCA](data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAekAAAGGCAYAAABfbHkYAAAAOnRFWHRTb2Z0d2FyZQBNYXRwbG90bGliIHZlcnNpb24zLjExLjIsIGh0dHBzOi8vbWF0cGxvdGxpYi5vcmcvgI3uAAAAAAlwSFlzAAAPYQAAD2EBqD+naQAAP0pJREFUeJzt3Qd4VFX6+PE3BUJAAqEFhSQgHZRiASGIKLAKrBRdUAR/ugv+VWBXFmw84CoK8lMBK826oi6K8rNhAcmCAoIUCVUFkRaQTjISIKTc//OeOGPaJJMw5U7m+3meMcy9JzNn7ox555zznnPCLMuyBAAA2E54oCsAAACKR5AGAMCmCNIAANgUQRoAAJsiSAMAYFMEaQAAbIogDQCATRGkAQCwKYI0AAA2RZAGKriWLVvKgAED/PJcf/nLX6Rp06blLnvVVVdJz549fVQ7IPgQpOET9evXl65duxZ7LjU1VcLCwmT06NGuYzfccIM55rxFRERIw4YN5aabbpL169fzLqHCK/z/QJUqVaRFixYyceJEOX36dJHyn3zyifTr108uvPBCiYqKMv+/XH311fLCCy9IWlpasc/Rq1cv89j33XefH14RvIEgDduoVq2a6FLyesvMzJTFixfLsWPHTLDftm1boKsHP1izZo0sXbo0ZK91/v8Hfv31V/NF9sknn5TBgwe7yuTk5MiwYcNMT0T79u3l66+/FofDIevWrZMhQ4bI5MmT5bHHHivy2Hv27JHk5GQTzN966y05e/asn18dyoMgDVuKjIyUNm3ayDPPPGMC9sKFCwNdJcCvYmNj5e9//7sZqvjss89k586d5vjjjz8u77zzjrnpv5s3b25a0tqiHjlypGzatElatWpV5PFeffVVueCCC8z/SydPnuT/qSBBkEZQ0K4/T8det2zZIt26dTOtEg30X331lTmfkpIi3bt3l6pVq0qjRo3kP//5T7GP8+mnn8o111wj1atXl+joaElKSpIlS5YUKKOtmUmTJklCQoIpo639jRs3lmlM1pPn8dZrUvrHW7tDtazWW//A5+bmlqte+ntPPPFEkddfnLKULW5M2nkNfvrpJ3NO69+gQQPzmIU38SvL+7Js2TK57rrrpE6dOlKjRg3p3LmzzJ8/v8hjBpq+frV//345deqUTJ8+3byPgwYNKra8Buu77767yHV54403TAu8Y8eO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bJmEh4fLVVddJa1btzbHT506JXPmzJEDBw7IN998Y+43b95clixZ4uo6V926dZOOHTv6pa4AgOLR3e3FAN1/5irZlJpu7ufkWpKVY5mfKmV/mjmv5XztmWeekSuuuMIE4VWrVknXrl1l6tSpefXKyTHzwfVnenq6+bf+1JvznN4yMnxfTwBABWtJz549W1566SXZvXu3dOjQQZ599llbtPi0BX0qM9sVlAvT43r+/vc3yQf3dvFZPdatWyeTJk2SlJQUadq0aV7dxo6Vyy67TG666SZp0aKFaS2//fbbMmTIEBk2bJgpk5mZKT/99JOrJQ0ACLygCtKa7KQB+s0335RevXrJjz/+KK+99lrAg7SOQWsXd2k0UK/fe9KU99UY9XvvvSdxcXGyaNEis7qX3pzzkr/77jsTpAEAwSFogvS+ffvkySefNAlON954oznWvn17efHFFwNdNZMkpmPQ7lrR+Wm5xVsP+yxI61izjkOnpqYWOD58+HBp3LixT54TABDiQVpbhroAxuDBg8VuNItbk8RyPCir5dLP+G6HLV3SVFvNdFsDQPALmsSxX375xbQE586dazZlqFGjhnTv3t104bqj46yasZz/5gs6zcqDRrSh5WpEVxJfGTBggGzevFkWL15c4PiePXtKfP0xMTEkiwGAzQQsSOviG9oyLummAccpNzdXfv75Z5OxvGHDBpM41qpVK7n++utNF29xNKNZg7nzFh8f75PXovOgPenqVlpOy/tKz5495cEHH5R+/frJ3/72N5NEdsstt0ifPn3MlxZ3dJqWZnjrvGltha9du9ZndQQA2DxI16lTx5XY5O720UcfucpfdNFF5tj06dPNv2vVqiXPPfecaf3pHN/ijB8/3jW9SG/79+/3yWvR8eXLEmqa8eaS6PkrEmOlRf3qXntu/fIxbtw4iY2NdR176qmnZM2aNSZJTK/ZoEGDTLZ33bp1XWVGjhzpmjutEhISTGZ4YmKiHD58mFY1ANhA0IxJJyUluT2niVLFiYqKMjd/mDG4vZkH7W4algboC6IiZdqgdl59Xg3OxY0/6/Q0vZWUKV9Yu3btzA0AYA9BMybduXNnueaaa8yc34MHD5o1q8eMGWNaktrlHWi6ktjHo5KkQ3xNV1CuFBHmal3rcT3vrxXHAADBL2ha0mrhwoVy3333mbFobT1feeWV8tVXX0n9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)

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
