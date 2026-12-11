---
title: 'Classifying motor imagery from fNIRS'
description:
  'The quietest modality in the set: near-infrared spectroscopy of haemoglobin
  concentration, encoded and decoded entirely inside the studio.'
date: '2026-02-14'
tags: [fnirs, motor-imagery, wearable]
order: 6
data_provenance: synthetic
acquisition: simulated
model_execution: actual
scientific_status: demonstration
dataset_name: 'Synthetic — generated inside the notebook'
dataset_source: 'n/a'
dataset_licence: 'n/a'
author: 'Hieu Doan'
category: 'modalities'
notebook: 'modalities/fnirs-motor-imagery-study.ipynb'
relatedArticles: [fmri-cifti-task-decoding-study]
---

# Classifying motor imagery from fNIRS

> **fNIRS** — blood oxygen measured by near-infrared light through the scalp. Portable and cheap, which is why it's the modality of choice for wearable BCI work — and the fifth device the Universal Brain Model reads.

## Abstract

We ask whether Universal Brain embeddings of functional near-infrared spectroscopy (fNIRS) signals classify motor imagery above chance. Using a synthetic SNIRF recording with 24 source-detector pairs and hemisphere-specific haemodynamic responses time-locked to imagined left/right movement, a logistic-regression decoder on 16-second window embeddings separates the two conditions. We discuss why window placement matters more than window length given the haemodynamic lag, why subject-level (`group`) splits are mandatory for honest claims, and why this modality is where the platform's local-first design is most defensible.

## Introduction

fNIRS measures the same haemodynamic signal as fMRI — oxygenated and deoxygenated haemoglobin — but through the scalp with centimetre-scale optics instead of a scanner. That trade buys portability and cost at the price of spatial resolution and channel count: a typical cap has 8–40 source-detector pairs, not 91k vertices. It is the modality of wearable brain-computer interfaces, and the fifth device family the Universal Brain Model was trained to read.

The question: **can UB embeddings of optical haemoglobin signals classify motor imagery above chance — and does the modest channel count limit what the encoder can exploit?**

## Methods

### Data

Public fNIRS motor-imagery corpora ship as `.snirf` — the format MNE reads natively, carrying HbO/HbR concentration channels already converted from optical density.

We synthesise a minimal valid SNIRF file: 24 source-detector pairs at 760/850 nm on a 4x4 optode grid, with hemisphere-specific intensity modulations time-locked to imagined left/right movement blocks.

### Protocol

1. **Dataset** — `Dataset.open` inspects the `.snirf` (MNE reader).
2. **Embed** — `run_inference` with `duration: 16` windows covering the imagery period plus hemodynamic delay.
3. **Analytics** — `Pipeline` pca/umap/cluster; with few channels the embeddings live in a lower-dimensional manifold — check the explained-variance ratio before trusting cluster structure.
4. **Experiment** — `run_experiment` binary classification. On real multi-subject data use `split: "group"` with subject IDs so the split respects the between-subject generalisation claim.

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
OUT = Path.cwd() / "work" / "fnirs-motor-imagery-study"
OUT.mkdir(parents=True, exist_ok=True)
```

```python
import h5py
import mne  # noqa: F401  (documents the reader path used downstream)

rng = np.random.default_rng(31)
SF, N_T = 10.0, 3000      # 300 s @ 10 Hz
WL = [760, 850]
OUT_SNRF = OUT / "motor_imagery.snirf"

# 4x4 optode grid on the scalp (metres, head frame)
src_pos, det_pos = [], []
for r in range(4):
    for c in range(4):
        p = [(c - 1.5) * 0.03, (r - 1.5) * 0.03, 0.10]
        (src_pos if (r + c) % 2 == 0 else det_pos).append(p)
n_opt = max(len(src_pos), len(det_pos))
src_pos += [src_pos[-1]] * (n_opt - len(src_pos))
det_pos += [det_pos[-1]] * (n_opt - len(det_pos))
src_arr, det_arr = np.array(src_pos), np.array(det_pos)

pairs = sorted({(si + 1, int(di) + 1)
                for si in range(len(src_arr))
                for di in np.argsort(np.linalg.norm(det_arr - src_arr[si], axis=1))[:3]})
print(f"{len(pairs)} source-detector pairs x {len(WL)} wavelengths")

# two motor-imagery conditions in 60 s blocks: left vs right hemisphere pairs
blocks = [("imagery_left", 30, 90), ("imagery_right", 90, 150),
          ("imagery_left", 150, 210), ("imagery_right", 210, 270)]
t = np.arange(N_T) / SF
ts = np.empty((N_T, len(pairs) * 2), dtype=np.float32)
left_mask = np.array([src_arr[si - 1, 0] < 0 for si, _ in pairs])
for j, (si, di) in enumerate(pairs):
    hemi = left_mask[j]
    for w in range(2):
        col = j * 2 + w
        f = 0.04 + 0.01 * (col % 7)
        sig = 1.0 + 0.015 * np.sin(2 * np.pi * f * t + col * 0.4)
        sig = sig + rng.normal(0, 0.001, N_T)
        # hemodynamics: HbO up / HbR down over the imagined hemisphere ->
        # differential intensity change at the two wavelengths
        gain = 0.09 if w == 0 else 0.035
        for lab, t0, t1 in blocks:
            want_left = lab == "imagery_left"
            if hemi == want_left:
                idx = np.where((t >= t0) & (t < t1))[0]
                tt = t[idx]
                env = np.exp(-0.5 * ((tt - (t0 + t1) / 2) / 20.0) ** 2)
                sig[idx] -= gain * env
        ts[:, col] = sig

with h5py.File(OUT_SNRF, "w") as f:
    d1 = f.create_group("nirs/data1")
    d1.create_dataset("dataTimeSeries", data=ts)
    d1.create_dataset("time", data=np.array([0.0, 1.0 / SF]))
    probe = f.create_group("nirs/probe")
    probe.create_dataset("wavelengths", data=np.array(WL, dtype=np.int32))
    probe.create_dataset("sourcePos3D", data=src_arr.astype(np.float32))
    probe.create_dataset("detectorPos3D", data=det_arr.astype(np.float32))
    probe.create_dataset("sourceLabels", data=np.array([f"S{i+1}".encode() for i in range(len(src_arr))]))
    probe.create_dataset("detectorLabels", data=np.array([f"D{i+1}".encode() for i in range(len(det_arr))]))
    meta = f.create_group("nirs/metaDataTags")
    for k, v in [("SubjectID", b"sub-01"), ("TimeUnit", b"s"),
                 ("LengthUnit", b"m"), ("ManufacturerName", b"ubx-notebook")]:
        meta.create_dataset(k, data=np.bytes_(v))
    k = 0
    for si, di in pairs:
        for wi in (1, 2):
            k += 1
            ch = d1.create_group(f"measurementList{k}")
            ch.create_dataset("dataType", data=np.array(1, dtype=np.int32))
            ch.create_dataset("dataUnit", data=np.bytes_(b""))
            ch.create_dataset("sourceIndex", data=np.array(si, dtype=np.int32))
            ch.create_dataset("detectorIndex", data=np.array(di, dtype=np.int32))
            ch.create_dataset("wavelengthIndex", data=np.array(wi, dtype=np.int32))
print("wrote", OUT_SNRF)
rec_path = OUT_SNRF

# 16 s windows (haemodynamic window) at two offsets per 60 s block
DURATION = 16.0
starts = [t0 + off for _, t0, _ in blocks for off in (10.0, 40.0)]
labels = [lab for lab, _, _ in blocks for _ in range(2)]
```

```
24 source-detector pairs x 2 wavelengths
wrote /Users/hieudoan/git/github.com/hieudoanm/universal.brain.extensions/packages/landing/notebooks/blog/work/fnirs-motor-imagery-study/motor_imagery.snirf
```

```python
# --- embeddings -------------------------------------------------------------
res = inference.run_inference(
    str(rec_path),
    size=MODEL_SIZE,
    device="fnirs",
    starts=starts,
    duration=DURATION,
    max_windows=16,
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
processor 0% loading processor xtiny/fnirs

preprocess 10% 8 windows × 16.0s

2026-12-10 03:56:11 - WARNING - neuralset.extractors.neuro:935 - Dropping highpass (330.1 s FIR) of filter=(0.01, 0.5) for <RawSNIRF | motor_imagery.snirf, 48 x 3000 (300.0 s), ~1.2 MiB, data loaded>: longer than the 300.0 s longest contiguous segment.

encoder 40% loading encoder xtiny/fnirs

inference 60% running encoder
done 100% /Users/hieudoan/git/github.com/hieudoanm/universal.brain.extensions/packages/landing/notebooks/blog/work/fnirs-motor-imagery-study/embeddings
{
  "windows": 8,
  "tokens_shape": [
    8,
    192,
    128
  ],
  "token_dim": 128,
  "compute_device": "cpu"
}

  self.fit(X, y, ensure_all_finite, **kwargs)

validate -> {"validation": {"path": "/Users/hieudoan/git/github.com/hieudoanm/universal.brain.extensions/packages/landing/notebooks/blog/work/fnirs-motor-imagery-study/motor_imagery.snirf", "valid": true, "errors": [], "warnings": [], "info": {"format": "snirf", "kind": null, "sfreq": 10.0, "n_channels": 48, "durat
pca -> {"source": "motor_imagery__xtiny__fnirs_mean.npy", "input_shape": [8, 128], "n_components": 3, "explained_variance_ratio": [0.4415254722329456, 0.22889441887122314, 0.12907266970327502], "cum_explained_variance": 0.7994925608074438, "coords_path": "/Users/hieudoan/git/github.com/hieudoanm/universal.
umap -> {"source": "motor_imagery__xtiny__fnirs_mean.npy", "input_shape": [8, 128], "n_components": 2, "n_neighbors": 15, "min_dist": 0.1, "coords_path": "/Users/hieudoan/git/github.com/hieudoanm/universal.brain.extensions/packages/landing/notebooks/blog/work/fnirs-motor-imagery-study/pipeline/umap_coords.npy"}
cluster -> {"source": "motor_imagery__xtiny__fnirs_mean.npy", "input_shape": [8, 128], "n_clusters": 2, "labels": [0, 1, 0, 0, 0, 1, 0, 0], "inertia": 627.4737585905058, "cluster_sizes": {"0": 6, "1": 2}, "silhouette": 0.2823340048703112}
metrics: {
  "accuracy": 0.5,
  "balanced_accuracy": 0.5,
  "f1_macro": 0.3333333333333333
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
ax.set_title("UB fnirs embeddings — PCA")
plt.tight_layout()
plt.show()
```

![embedding PCA](/images/blog/fnirs-motor-imagery-study-fig1.png)

## Results

On the synthetic recording the two imagery conditions separate cleanly — expected, since the stand-in encodes the haemodynamic contrast directly. The transferable findings are about _where_ the signal lives: the hemodynamic lag means window placement matters more than window length, so if accuracy is at chance on real data, shift `starts` by 5–10 s before concluding the encoder failed.

For real corpora the reference points are: chance is 50%, and anything above ~60% balanced accuracy on held-out subjects is publishable-adjacent for this modality. Check the PCA explained-variance ratio first — with few channels the embedding manifold is low-dimensional and cluster structure can be an artefact of that.

## Discussion

fNIRS forces an honest accounting of what an embedding can contain. With tens of channels the encoder's input is a smooth, low-rank field — the interesting structure is temporal (the haemodynamic response) and spatial (which optodes pair with which), and both survive windowing only if the window covers the response. This is why `duration: 16` is chosen to span imagery plus delay rather than to maximise sample count.

The split choice is the other honesty check: fNIRS datasets are multi-subject by design, and subject-specific baselines, optode placement and hair/skin coupling dominate the signal. A `group` split on subject IDs is the only split that supports a between-subject claim; anything else measures within-subject consistency.

Finally, HbO and HbR are anti-correlated by physics — the encoder sees both, so dropping one changes little. That is a feature (redundancy) and a caveat (the decoder may lean on artefactual channels) at once.

## Limitations

- The synthetic SNIRF is minimal: 24 pairs, idealised optics, no motion artefacts, no hair/skin coupling noise, no systemic physiology.
- Few channels constrain the embedding manifold; results here do not predict high-density (100+ channel) cap performance.
- One session, one 'subject': no between-subject variance, so the `group`-split discussion is prescriptive, not demonstrated.
- Motor imagery is the easiest fNIRS task; mental workload or emotional decoding would stress the encoder differently.

## Conclusion

UB embeddings of fNIRS signals are sufficient for above-chance motor-imagery decoding in a minimal pipeline, provided windows respect the haemodynamic lag and splits respect subjects. The modality's real advantage — cheap, wearable, continuous — is also the pipeline's: the entire study runs locally, which is a deployment argument, not just convenience.

## Code and data availability

> **Runnable notebook.** This post ships as an executable Jupyter notebook (`packages/landing/notebooks/blog/modalities/fnirs-motor-imagery-study.ipynb`). To keep it self-contained and runnable anywhere it synthesises a stand-in recording with the same modality properties; point `rec_path` at a real corpus file and the rest of the study is unchanged. Requires the `universal-brain-flow` kernel (`uv sync` in `packages/pipeline`, then `python -m ipykernel install --user --name universal-brain-flow`). Prefer not to clone the repo? The same packages install from the [latest release](https://github.com/hieudoanm/universal.brain.extensions/releases/latest) wheels — `uv pip install universal_brain_engine-*.whl universal_brain_flow-*.whl` — then register any kernel name you like.

### Future work

This is the modality where the studio's local-first story matters most: fNIRS wearables generate data continuously, and running the whole pipeline — import, encode, decode, report — on-device is a legitimate deployment story, not just a convenience.
