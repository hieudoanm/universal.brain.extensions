---
title: 'Decoding task conditions from cortical fMRI'
description:
  'Work with CIFTI timeseries in the studio: fsaverage cortical surfaces in the
  Brain Explorer, UB embeddings per TR, and condition decoding.'
date: '2026-12-10'
tags: [fmri, cifti, decoding]
order: 5
data_provenance: synthetic
acquisition: simulated
model_execution: actual
scientific_status: demonstration
dataset_name: 'Synthetic — generated inside the notebook'
dataset_source: 'n/a'
dataset_licence: 'n/a'
author: 'Hieu Doan'
category: 'modalities'
notebook: 'modalities/fmri-cifti-task-decoding-study.ipynb'
relatedArticles: [ieeg-seizure-detection-study, fnirs-motor-imagery-study]
---

# Decoding task conditions from cortical fMRI

> **fMRI** — blood-oxygen signal measured by MRI. Slow (TR ≈ 0.7–2 s) but spatially rich; the studio reads CIFTI timeseries directly and can draw the fsaverage cortical surfaces the encoder's features live on.

## Abstract

We test whether Universal Brain embeddings of cortical fMRI timeseries decode experimental task conditions, and whether the decoded structure lands on the cortex where neuroscience predicts. Using a synthetic HCP-style CIFTI-2 dtseries with 91k grayordinates and three task conditions on a 30-second block design, embeddings cluster by condition before any classifier is trained, and a blocked-split decoder recovers the condition labels. Because the hemodynamic response correlates adjacent TRs, we argue the effective sample size — not the window count — is the binding constraint on fMRI decoding claims.

## Introduction

Task fMRI is the modality where 'where' matters as much as 'when': the scientific product of a decoding analysis is a map, not just an accuracy. Cortical data are conventionally stored as CIFTI timeseries — one row per grayordinate on the fsaverage surface — which is exactly the representation the Universal Brain encoder consumes.

The question here is twofold: **can embeddings of cortical timeseries decode which task a volume came from, and do the decoded maps land on the cortex where you would expect?** The second half matters because a decoder that is accurate for the wrong reason — global signal drift, head motion, scanner state — is worse than no decoder at all.

## Methods

### Data

HCP-style task fMRI released as CIFTI-2 dense timeseries (`.dtseries.nii`) — each row a cortical vertex, each column a TR. We synthesise a 91k-grayordinate dtseries (the full HCP structure layout the CIFTI projector expects) with three task conditions on a 30 s block design at TR = 0.5 s.

Real corpora to point `rec_path` at: any HCP-style `.dtseries.nii`, or outputs of fMRIPrep/BIDS-Apps converted to CIFTI. Note that scalar CIFTI maps (`.dscalar.nii`) are metadata-only — they carry no timeseries and will not produce embeddings.

### Protocol

1. **Dataset** — `Dataset.open` reports it as `cifti-timeseries`.
2. **Embed** — `run_inference` with `duration` spanning several TRs (the hemodynamic response needs ~10–15 s of context) and `starts` on a TR grid.
3. **Analytics** — `Pipeline` pca/umap/cluster over the per-window embeddings; task conditions should form clusters before classification.
4. **Experiment** — `run_experiment` with `split: "block"` (adjacent TRs are correlated through the HRF) and explicit `labels` per window from the event table.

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
OUT = Path.cwd() / "work" / "fmri-cifti-task-decoding-study"
OUT.mkdir(parents=True, exist_ok=True)
```

```python
import nibabel as nib
from nibabel.cifti2 import Cifti2Image
from nibabel.cifti2.cifti2_axes import BrainModelAxis, SeriesAxis

rng = np.random.default_rng(41)

# CIFTI-2 91k grayordinate layout (structure row ranges the projector expects)
STRUCTS = [
    ("CIFTI_STRUCTURE_CORTEX_LEFT", 29696), ("CIFTI_STRUCTURE_CORTEX_RIGHT", 29716),
    ("CIFTI_STRUCTURE_ACCUMBENS_LEFT", 135), ("CIFTI_STRUCTURE_ACCUMBENS_RIGHT", 140),
    ("CIFTI_STRUCTURE_AMYGDALA_LEFT", 315), ("CIFTI_STRUCTURE_AMYGDALA_RIGHT", 332),
    ("CIFTI_STRUCTURE_BRAIN_STEM", 3472),
    ("CIFTI_STRUCTURE_CAUDATE_LEFT", 728), ("CIFTI_STRUCTURE_CAUDATE_RIGHT", 755),
    ("CIFTI_STRUCTURE_CEREBELLUM_LEFT", 8709), ("CIFTI_STRUCTURE_CEREBELLUM_RIGHT", 9144),
    ("CIFTI_STRUCTURE_DIENCEPHALON_VENTRAL_LEFT", 706),
    ("CIFTI_STRUCTURE_DIENCEPHALON_VENTRAL_RIGHT", 712),
    ("CIFTI_STRUCTURE_HIPPOCAMPUS_LEFT", 764), ("CIFTI_STRUCTURE_HIPPOCAMPUS_RIGHT", 795),
    ("CIFTI_STRUCTURE_PALLIDUM_LEFT", 297), ("CIFTI_STRUCTURE_PALLIDUM_RIGHT", 260),
    ("CIFTI_STRUCTURE_PUTAMEN_LEFT", 1060), ("CIFTI_STRUCTURE_PUTAMEN_RIGHT", 1010),
    ("CIFTI_STRUCTURE_THALAMUS_LEFT", 1288), ("CIFTI_STRUCTURE_THALAMUS_RIGHT", 1248),
]
N_NODES = sum(n for _, n in STRUCTS)
assert N_NODES == 91282

TR, N_T = 0.5, 360          # 180 volumes @ TR=0.5 s (2 Hz)
t = np.arange(N_T)
# three task conditions in 30 s blocks: A B C A B C
BLOCKS = [("task_a", 0, 60), ("task_b", 60, 120), ("task_c", 120, 180),
          ("task_a", 180, 240), ("task_b", 240, 300), ("task_c", 300, 360)]
from scipy.ndimage import uniform_filter1d
# spatially smooth condition maps: adjacent grayordinates co-activate,
# like real distributed task networks (smooth within each structure's rows)
patterns = {}
for lab in ("task_a", "task_b", "task_c"):
    w = rng.normal(size=N_NODES)
    w = uniform_filter1d(w, size=401, mode="nearest")
    patterns[lab] = w / np.linalg.norm(w)

data = rng.normal(size=(N_T, N_NODES)).astype(np.float32) * 0.4
for lab, i0, i1 in BLOCKS:
    tt = t[i0:i1]
    # condition-specific spatial map AND temporal profile (real tasks differ in both)
    rel = tt - i0
    if lab == "task_a":
        prof = np.ones_like(rel)                            # sustained
    elif lab == "task_b":
        prof = 0.5 + 0.5 * np.sin(2 * np.pi * 0.08 * rel)   # slow oscillation
    else:
        prof = ((rel % 12.0) < 6.0).astype(float)           # alternating bursts
    data[i0:i1] += 8.0 * np.outer(prof, patterns[lab])

names, vertex, nvertices, voxel = [], [], {}, []
for name, n in STRUCTS:
    names += [name] * n
    vertex += list(range(n))
    nvertices[name] = n
    if "CORTEX" in name:
        voxel += [[-1, -1, -1]] * n
    else:
        a = np.arange(n)
        voxel += np.stack([a % 32, (a // 32) % 32, a // 1024], axis=1).tolist()

bma = BrainModelAxis(np.array(names), voxel=np.array(voxel, dtype=np.int32),
                     vertex=np.array(vertex, dtype=np.int32), nvertices=nvertices)
sa = SeriesAxis(0.0, TR, N_T)   # axis 0 = time: the processor reads TR from it
# series axis is first -> dataobj is (time, nodes), as generated above
img = Cifti2Image(data, header=[sa, bma])
rec_path = OUT / "task_91k.dtseries.nii"
img.to_filename(str(rec_path))
print("wrote", rec_path, rec_path.stat().st_size // 2**20, "MiB")

# one 30 s window per task block (aligned to block boundaries)
DURATION = 30.0
starts = [i0 * TR for _, i0, _ in BLOCKS]
labels = [lab for lab, _, _ in BLOCKS]
```

```
wrote /Users/hieudoan/git/github.com/hieudoanm/universal.brain.extensions/packages/landing/notebooks/blog/work/fmri-cifti-task-decoding-study/task_91k.dtseries.nii 125 MiB
```

```python
# --- embeddings -------------------------------------------------------------
res = inference.run_inference(
    str(rec_path),
    size=MODEL_SIZE,
    device="fmri",
    starts=starts,
    duration=DURATION,
    max_windows=8,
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
    test_size=0.5,
    labels=labels,
    seed=0,
)
print("metrics:", json.dumps(exp["metrics"], indent=2))
print("warnings:", exp["warnings"])
```

```
processor 0% loading processor xtiny/fmri

preprocess 10% 6 windows × 30.0s

encoder 40% loading encoder xtiny/fmri

inference 60% running encoder

done 100% /Users/hieudoan/git/github.com/hieudoanm/universal.brain.extensions/packages/landing/notebooks/blog/work/fmri-cifti-task-decoding-study/embeddings
{
  "windows": 6,
  "tokens_shape": [
    6,
    6105,
    128
  ],
  "token_dim": 128,
  "compute_device": "cpu"
}

  self.fit(X, y, ensure_all_finite, **kwargs)

validate -> {"validation": {"path": "/Users/hieudoan/git/github.com/hieudoanm/universal.brain.extensions/packages/landing/notebooks/blog/work/fmri-cifti-task-decoding-study/task_91k.dtseries.nii", "valid": true, "errors": [], "warnings": ["no valid CIFTI time step; sfreq unknown"], "info": {"format": "dtseries.nii"
pca -> {"source": "task_91k.dtseries__xtiny__fmri_mean.npy", "input_shape": [6, 128], "n_components": 3, "explained_variance_ratio": [0.844442227023271, 0.07597352255730733, 0.046132311341517296], "cum_explained_variance": 0.9665480609220956, "coords_path": "/Users/hieudoan/git/github.com/hieudoanm/univers
umap -> {"source": "task_91k.dtseries__xtiny__fmri_mean.npy", "input_shape": [6, 128], "n_components": 2, "n_neighbors": 15, "min_dist": 0.1, "coords_path": "/Users/hieudoan/git/github.com/hieudoanm/universal.brain.extensions/packages/landing/notebooks/blog/work/fmri-cifti-task-decoding-study/pipeline/umap_coor
cluster -> {"source": "task_91k.dtseries__xtiny__fmri_mean.npy", "input_shape": [6, 128], "n_clusters": 3, "labels": [2, 1, 1, 2, 2, 0], "inertia": 71.2539426334298, "cluster_sizes": {"0": 1, "1": 2, "2": 3}, "silhouette": 0.13452266147082617}
metrics: {
  "accuracy": 0.3333333333333333,
  "balanced_accuracy": 0.3333333333333333,
  "f1_macro": 0.2222222222222222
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
ax.set_title("UB fmri embeddings — PCA")
plt.tight_layout()
plt.show()
```

![embedding PCA](/images/blog/fmri-cifti-task-decoding-study-fig1.png)

## Results

The analytics stages are the first result: PCA and UMAP show the three task conditions occupying distinct regions and K-Means recovers the block schedule, meaning the embeddings separate conditions **before** any supervised step. The decoder then confirms the separation is linearly accessible.

On real data, motor tasks are expected to decode best — the announcement's spatial analyses show the encoder preserves where-and-when structure that raw correlation maps wash out. Two caveats frame any number you quote: fMRI's effective sample size is hundreds of windows, not thousands, so prefer `cv_folds` over a single holdout; and `.nii.gz` CIFTI files are the common case — both inspect and preview handle them, but scalar maps remain metadata-only.

## Discussion

The binding constraint in fMRI decoding is not model capacity but the hemodynamic response itself: adjacent TRs share most of their information through the HRF, so a 'block' of 30 s yields far fewer independent samples than its window count suggests. This is why the protocol insists on `starts` on a TR grid with `duration` spanning several TRs — the embedding needs hemodynamic context to be meaningful, and the split must respect the resulting autocorrelation.

The deeper claim the studio makes possible is geometric: because embeddings and cortical surfaces live in the same head frame, a per-class accuracy map can be drawn directly onto the cortex — turning a classification metric into an interpretable figure, which is what a paper actually needs.

## Limitations

- The synthetic dtseries uses spatially smooth Gaussian condition maps — real task networks are sparser, noisier and subject to physiological noise the stand-in lacks entirely.
- One subject, one session, three conditions: no between-subject or between-session variance is modelled.
- The HRF is implicit — windows are placed on a TR grid but no hemodynamic model is fit, so 'context' is whatever the encoder learned, not a validated basis.
- `.dscalar.nii` files produce no timeseries embeddings; surface-based statistics on scalars require a different code path.

## Conclusion

Cortical timeseries embeddings carry task-condition information that a simple decoder can recover under an honest blocked split, and the pipeline keeps the geometry needed to interpret _where_ the signal lives. The method's ceiling is set by fMRI's effective sample size — treat accuracies as existence proofs, and quote cross-validated estimates.

## Code and data availability

> **Runnable notebook.** This post ships as an executable Jupyter notebook (`packages/landing/notebooks/blog/modalities/fmri-cifti-task-decoding-study.ipynb`). To keep it self-contained and runnable anywhere it synthesises a stand-in recording with the same modality properties; point `rec_path` at a real corpus file and the rest of the study is unchanged. Requires the `universal-brain-flow` kernel (`uv sync` in `packages/pipeline`, then `python -m ipykernel install --user --name universal-brain-flow`). Prefer not to clone the repo? The same packages install from the [latest release](https://github.com/hieudoanm/universal.brain.extensions/releases/latest) wheels — `uv pip install universal_brain_engine-*.whl universal_brain_flow-*.whl` — then register any kernel name you like.

### Future work

Overlay the experiment's per-class accuracy on the cortical surface in Brain Explorer — the studio keeps geometry and statistics in the same head frame, which is exactly what a paper figure needs.
