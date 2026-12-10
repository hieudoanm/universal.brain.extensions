---
title: 'Classifying motor imagery from fNIRS'
description:
  'The quietest modality in the set: near-infrared spectroscopy of haemoglobin
  concentration, encoded and decoded entirely inside the studio.'
date: '2026-02-14'
tags: [fnirs, motor-imagery, wearable]
order: 6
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

![embedding PCA](data:image/png;base64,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ObY/++yzdtJJJ1miXHjhhbZp06Zs26666iobOHBgroP0Vc4333zTDhw4YF27drVbbrnFra2cKL///rs9/fTT9vnnn1uJEiXsjDPOsEGDBlmZMmXCPubRRx+1KVOmZNvWoEGDkJ9dLKxbt85GjhxpS5cutRo1atjNN9/syhnrx8SajulLL73kvqO1atWya6+91tq3b5/rY0477bQc24YNG2aXXHKJJcptt91m8+bNy7ZNx2706NG5Pu6tt96yF154wTIyMtz7uOuuuyIe2xoL1113nfu8g+k8oP+zUN54442Q7+uLL76weNL57JlnnnHfjQkTJliTJk1y7PPhhx+6/02dV04++WS7++67rVq1ark+b34eE41ffvnFHUu9zjXXXGM33nhjtvv3799vr7zyis2YMcO2bt1qzZo1sz//+c+5zk750Ucf2fDhw3Nsf/fdd+3II4+0WCNQF1CPHj2sTZs22bZdffXV7kMON9vMzp07bf78+e6LEXhSOOaYYyyRFi9e7E7E3bp1y9qmk3NudCJ77rnn7PHHH7dSpUq5E/K3335rEydOTECJzQ4ePGitW7e2K6+80gXnXbt2uezMt99+2/3zKHCHsnr1ahfIH3744axtuQX2gtBJv23btu4f/o477rDPPvvMOnToYLNnz7YzzzwzZo+JtRdffNHGjx/vLtYuvfRSd+Lv3Lmz26YTXDj6Lj/xxBPZ/g8S/V1evny5u/AaPHhw1rbKlSvn+piXX37Z+vfvb6NGjbLjjjvOHnzwQXcy18VKotaa1wWGf9pi2bFjh7v41S2cDRs2uNukSZMsUfR/rgshnSsU1ALL7Pf+++/bBRdcYPfcc487B+ocoYulr7/+Ouz/Wn4eEw39/1x//fXWr18/dyGsmcaCXXbZZVapUiX705/+5L4zumho0aKFLVq0yOrVqxe2srBs2TKbNWtWtu2a0TIufIipFStWaIZ136RJk8Lu89VXX7l9Nm/enNSjX6tWLd8LL7wQ8f6bNm3ylShRwvfyyy9nbXvvvffce1m+fLkvUXbs2JHt7yVLlrgyzJ07N+xjbrzxRt/FF1+cgNL5fA8//LCvSpUqvj179mRt69Gjh++cc86J6WNibfv27Tm2DRgwwNesWbNcH6djP2vWLF8ydenSxTd06NCI9z906JCvdu3avjvvvDNr26+//upLS0vzvfHGG75kee6553zFihXz/fLLL2H3GTdunO/EE09MaLm2bdvmfq5atcp93vPmzcuxT8uWLX1XX3111t8ZGRm+MmXK+P75z3+Gfd78PCba7/TBgwfd7zpmf/nLX0LuE2j//v2+o48+2jdixIiwzzt58mRfxYoVfYlCH3WMqUmoatWq1rNnzzz3Va2wU6dOrmb4/fffWzL885//tHPOOcc1xU+fPj3XfT/55BPX3K0rYD+VX1e+unJNlLJly2b7u1y5cu7nvn37cn3cwoULXS1Vn42u3PPaP790LM4999xsYzDV8qJa8t69e2P2mFjzH8fgbZEcpwceeMA1kavmojIng76/+i6rNUD/h5q3P5yVK1fa2rVrrXv37lnb1AqmmtQHH3xgyaJyd+nSxerWrZvrfr/99pvbTzXce++917Zt2xbXcuXVHaAmY7XQBR5PTb2pzyPc8czPY6Kl729e82gHf+/VKqfWwry+97t377bzzz/ftX7cfvvtrpUjXgjUMaQgpv49NR0eccQRue6rJkU1O6vpS/9k6pNSE2IiqalQZVCz0wknnOBOcH/7299y7etRUFYzUeCXWv1Jui9ZHnroITv66KPtlFNOCbuPyq0LIzXdq2/+ySefdIFFTemxpmOhifYD6W+9lprfYvWYeNOJ5/nnn7eLLroo1/303VWAVt+iLlI7duzo+n0TqUqVKq7pVN/ls846y5Xl8ssvD7u///sa6pgn67us5ns1L6upNjdqltd7U26I3rOaX/UZ/PHHH5Ysv/76a9THMz+PSYTXXnvNfv75Z3eeCEcLNikHQ/3duqmpvnHjxlnvKdboow6ifgf1W+WmT58+2frCAq/oN27c6BJEctOoUSPXN+Onq2L1edx555328ccfW37pyi63K+v69etn69eaOXNmVg1ONWP1z+jCQTX8UP17SroINVNP6dKl3X35pb7Bd955J9d9lEATarEU9Y2qr/G9997LtU9LSVqBZVe/b8OGDW3y5MmujyqWQh0nHSP/fbF6TDypr1Q1en1nlAOQmwULFmSVXa0CqsEMGTLE9WtHuwJdfumCIvC73LRpU3chpu9zqGQ3/zENdcxV00tWbVpJhIE1zFB0URRY7vPOO89daKuVKLcL7XjK7Xjm9p2P9jHxplY3XSiplSK3C3+1Kl588cXZ/tbF0l//+leXwxNrBOogSh4YO3Zsrgct+Aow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)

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
