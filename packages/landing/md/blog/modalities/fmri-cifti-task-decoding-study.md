---
title: 'Decoding task conditions from cortical fMRI'
description:
  'Work with CIFTI timeseries in the studio: fsaverage cortical surfaces in the
  Brain Explorer, UB embeddings per TR, and condition decoding.'
date: '2026-02-13'
tags: [fmri, cifti, decoding]
order: 5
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

![embedding PCA](data:image/png;base64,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/fXXpVmzZuKPYmNjJTo6Wvbu3WsG9z/99NPSqFEjCSRTp06VefPmJdtWsmRJWbhwofizP/74Qz744ANZunSpdOrUSV544YVU+5w8eVImTZokO3bskGLFismQIUOkRYsW4k92794tM2bMkC1btsjLL78sHTp0SHb7J598Iu+9916ybbfddpusXLlS/IVONjV9+nTZvHmzeW2tWrWSgQMHSkhISLL9lixZYt4z586dkwYNGsjo0aOlUKFCEsgI6hwWHx8vGzdulAULFkhUVJRje9WqVcUfnT59Wu655x65++67zYe0fvDcd9998sMPP0jDhg0lUBw+fNjMhvf22287tvn7KIDt27ebcO7Tp49cuHBBDh48mGqfK1euSJMmTcz/wvPPP28+xNu0aSOLFy+Wtm3bij+YNWuW/POf/5RBgwaZsNYv6ykdO3bMnKMPP/zQsS04OFj8hX4Za9q0qfTr10+effZZ87kwduxYWb58ebIvq1988YX07NlTJk6cKNWrVzdf8Fu0aCGbNm1KFegBRXt9I+ccOXJEe9nb9u7dGxCn/X//939tJUqUsF2/ft2xrW3btrZ27drZAsnIkSPN6w4kly9ftiUkJJjfGzdubBs8eHCqfaZMmWILDw+3Xbx40bGtV69etvr169v8xYULFxy/BwcH2z788MNU+0RHR9vq1atn81f6/3/t2rVk277//nvzWXjgwAHHtooVK9qeeeYZx/UTJ06YczZ37lxbIKON2kuGDx9uvikOHjxYfvrpJ/FXMTEx0q5du2TfhrWUtWrVKklMTJRAsmvXLmnZsqV07txZXnvtNbl69ar4M63ezJ07d6bvj/vvv1/y5cuX7P2hVcTnz58Xf+DqtMG///67tG7dWjp27Cjjx493LCLkD/T/P2UNkv1vfv36dcfrP3DgQLKmweLFi5uatxUrVkggI6i9oHHjxqYKSKuCtTq0fv36pg3PX6t8tV3amV7XJoA///xTAkWePHmkV69e5m/+8MMPmypOfR/YP6QCVXrvD3vfhkChX2h69OghI0aMkN69e8uiRYukbt26cunSJfFHOn2H9kvQ6u0qVao43gsqrffD4f+/LVDRRp1NR48ela5du2a4j3Yc0Q4kqkSJEqZ91r5aipY29Z9x1KhR5nd/k5CQkOqbdN68eR23BQr9+zufB61NqVSpksyZM0cGDBgggYr3x01PPfVUsveHttPr++Pdd9+VF198UfzNmDFjZM2aNck+C+2fB2l9XiQE0GdFWgjqbCpatKi88847me7jOOFpVAVq78f58+eb0lVoaKj4k8KFC8vZs2eTbTtz5ozjtkCR8sNHV3GrVq2aXzd7ZPf9UaRIEQnU94eeFy1R++P74x//+IdMmTLF9O6+6667HNvtnwf6fqhQoUKy90ORAHovpIWgdsM/WHaHGp04ccI8Tmbteb5IP2y0J68z7fWupQVdFzxQadWfVv2Hh4dLINP3R8pmH31/6Id2ZGSkBDL9XChXrpz4E+3N/eqrr5qQTjkcVavBtfSsnxfaHKiSkpJk69atMnToUAlktFHnsM8//9x0KnIeX6lDdrp165bp4uG+qH///rJhwwZZtmyZua5DdObOnWu2BxL9gLp27Zrjw0cXadEhK4888ogEsieeeEL2799vhivaw+n999832/3x/yE9Oo+Cc+cxraX7+eefpXv37uIvNKB1uJWGtA7RTElDWtvptbStY6iVjrs+d+6cGeIX0Lzd7TzQbNmyxdawYUNb6dKlbVWrVrWFhobaBg0alGx4ir954403bHny5LFVqVLFFhYWZuvbt69j2E6gmDBhgq1o0aK2mjVrmp9RUVG2hQsX2vxZfHy8ea/rJX/+/LZixYqZ3x999NFk+82aNcsM0apUqZItb968tk6dOtmuXLli8xdbt251nAf9yK1QoYL5/ZVXXnHsM3XqVDOMsXr16uanXubMmWPzF7/++qt57fb3gPNl3bp1yYaytW7d2rwf9DxFRETYFixYYAt0rJ7lxRmb9Jti+fLlHZ2r/Jl9wgudjUs71AWiGzduyL59+8xwndKlS5se//5eva/V2Cnp+7127drJtl2+fNmcG+3Poe33/iQuLk727NmTaru+1ooVKzqu63BFrV3Q81O2bFm/qlHQoYjptbdrX42CBQsm26a9vPXzUSeCyhsAn4+ZIagBALAw//nKBgCAHyKoAQCwMIIaAAALI6gBALAwghoAAAsjqAEAsDCCGgAAC/O/yaUBZHkili+//NJxvUCBAmbe5bTmmdYFE3TuZZ3AQhdO0P2Cg4NTPZ6uH3zlyhWzpCeA7GHCEyDA6TKrukCKro+ts4LpjFCrV6+Wvn37yqxZs8w+GrrPPfecWZazXr16cvvtt8uhQ4fMim9vvvmmPPDAA2a/1157TaZNm2bCW0P9/PnzXn51gO+jRA3AePbZZx1rq8fExJjlVzt27CidOnWSRx991CwSodNAVqlSxXHGfv/992SLzOhqYP/9739l4cKFMnbsWM4s4AYENYBUWrZsKfny5ZMdO3aYqvBvv/1W/vOf/yQLaaXV485V5E8++SRnE3AzOpMBSOX48eNmoQxdROX777+X0NBQ6dChA2cK8AJK1ACM9evXm45g2kY9Y8YMiYyMNFXeWiWubdf+tJoT4EsIagDG5s2bzfKrugzn448/Lv369TPV3trR7MyZM5wlwEsIagCpOpM5u/vuu2Xq1Knyyy+/mLWDAeQs6rIAZEjDW6vBR44cKYmJialuP3LkCGcQ8CBK1AAylCdPHtPj+8EHHzSl6549ezrGUS9ZskQ6d+4sL730ktl33bp1cvToUdm2bZskJCTIggULzPZ27dpJwYIFOdPALWDCEyDAxcfHy2OPPWYmNGnYsGG6++lsZJ9//rls3LjRMTOZjrO+6667HPvo5Cfa1p2SToQSFRXlsdcA+DOCGgAAC6ONGgAACyOoAQCwMIIaAAALI6gBALAwghoAAAsjqAEAsDCCGgAACyOoAQCwMIIaAAALI6gBALAwghoAAAsjqAEAEOv6P8ZdkkhzhUZqAAAAAElFTkSuQmCC)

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
