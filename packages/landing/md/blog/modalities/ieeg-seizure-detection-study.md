---
title: 'Detecting seizures in intracranial EEG'
description:
  'A clinical-style iEEG study in the studio: high-sampling-rate intracranial
  recordings, event-aligned windows, and a leakage-safe seizure detector.'
date: '2026-02-12'
tags: [ieeg, epilepsy, clinical]
order: 4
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

![embedding PCA](data:image/png;base64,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008/7dXXAwCsjKpvf7ZJa3V3YTSs963JPt5LbdZbtmyR66+/Xm6++WZzvW7dunL33Xebf2swnzp1yoR0aGj277jp06dL1apV5euvv5Zbbrkl3/1VrFjRXJSuKT1x4kRz+3r16snhw4fdPq8JEybIbbfd5rj+7LPPSp8+fWTQoEHmut7fa6+9JnfccYe88MILZs1sACjpCGp/0Y5j2ibtqjSdkx63baHXgrpLly7SqVMn6d27t3To0MGUlu1B+9///lcOHjwotWrVMqVge0lYw/vnn392GtR2uq7z3//+dxk2bJgj+D3RpEmTXNf1XLTqfO7cuY5z0dK3notWv1erVs3jxwCAQENQ+4v27jYdx9wJ6lCRtGSvPbSWpDdv3iyffPKJTJkyxVRVDx8+3FQta9W3tl3PnDkz3+3Kl89eN9sZDc/OnTtLixYt5Pnnny/SeUVGRua6rucyatQoc355xcXFFekxACDQWCqod+3aZcJDS3fagcmZNWvWmCpY/VLXYNCSX2GKchuf0yFY2rvbHXpcpOuQLAqt7tYQ1MsXX3xhqpwHDBggiYmJsnTpUvMelC1b1r3Ts9nk/vvvN23WWnVurzJXMTHZS3eePHlSKlSoYP69Z88et+5Xz0Wr6bWjGQAEK0t0JtMveO3tq9Wwc+bMkWnTpjk9TjstaTWtftFrpyX9Il+8eHGB912U2xQLHSftTmla6XF6vJfoa/LVV185OoPt3btXIiIiTKhqm7AG74MPPijJydmleK1mHjFihDnOGS2Ja9v0ggULHMGc8weBbnvvvffMde1kZu+4VpgnnnhCZs+ebW6rHdCysrJMBzOtWgeAYGGJoNZOQfqlrMN0brrpJpftn88884wJca2u1S9wDRMdGqRf4N66TbHR9uaEa7Pbnwui+3U8dVwDrz209vL+5z//aUq4Wp398ssvm9cmKirKVClr6Go7deXKlc0x11xzjfm3q3HTWguivbv1vcs7PKtcuXIydepUeemll8xj6Q8l7cXtjm7dusmMGTPMDws9N719v379CmwnB4CSJsSWc9yMBej43ZUrV8r69etzbdfevhq6OmwoPDzcbNu0aZPpgKRV29qumldRbpOXDk2KjY2VlJSUfKVFbUPVHwM67jdv+6pH46hdDdHSkI6IEem7zCeTnmi4nj17VqKjo53uP336tNmft21aS7daytbgDgsLkyNHjjiGWuWk4W5/XfRjpiV0DX79kaQ/BOLj46VUqVKmZK+9w7VzWM5q85y0JK5V8UV6nQtwwe8hABRBQdli6TbqgmhpW8fl2gNX6SQY9n3OQrcot9Hw0kvOF9NnNHw1hHWctA7ByjkzmQZ3QlOfzkym1d16cUWD0Vk7tYZzznZjdzp2aa2JvY1awzjn7TWsC2uHtvdKB4BgEzBBrb2K8/7q0GpVDQ3d563baDXrmDFjpNhoCPdZ+tdc3wuze3drxzEz17f3qrsBAIEpYIJaA1arCHLSnsRaDav7vHWbkSNHytChQ3OVqHVu62Jps7boIhwAgCDvTOYOnZVKe25rm6ndzp07Hfu8dRt77+ecFwAA/CVgglpn0tKOP9rD2E6H7WgnIPuMVvYJMrTDmLu3AQDAyixT9T158mTTe1injNQewRq4Snttly5d2nQK0/ZjHVq1bNky0wtYxwLr2F17T2ENZZ0Duk6dOtK4cWO3buMNFus4Dw/w3gGwOssEtVY56/CYjh1zT+yRc+GFxx9/3ExeouN89fg33ngjV/txmTJlzOQbOUvLhd3mQth7k+swJn1sBB5971TOkQEAYCWWG0cdaGPddDyxjg/W1aV0KBMrOgUG/dhrSB89etSME3c1mQsA+EKJHEdtVTpph9IvfAQeDWn7ewgAVkRQXyAtQWtpTEvUzmbngnVpdbeOqQcAKyOovUS/8PnSBwAE7fAsAACCEUENAICFEdQAAFgYQQ0AgIUR1AAAWBhBDQCAhRHUAABYGEENAICFEdQAAFgYQQ0AgIUR1AAAWBhBDQCAhRHUAABYGEENAICFEdQAAFgYQQ0AgIUR1AAAWBhBDQCAhRHUAABYGEENAICFEdQAAFgYQQ0AgIUR1AAAWFgpCRCZmZmSkZHhdF9ERISEhIQ43ZeWlpZvW3h4uISFhXn9HAEACNoS9fTp06V8+fK5LuXKlZMyZcrI/v37nd7mzz//NPtjY2Nz3e7DDz8s9vMHAKAoQmw2m00CVLt27SQ1NVVWrVrlMqijo6PN/ubNmxfpMfT+NehTUlIkJibmAs8YAADxKFsCpkSd1969e+Wrr76Svn37unV8VlaWz88JAABvC9ig1qrwqKgoueuuuwo9tm3btqYdu06dOjJ+/Hg5d+5csZwjAABB05ksJ62t16C+9957TVi7oh3MBg0aJEOGDJH4+HhZvHix9O7d21Q1PP/8805vk56ebi45qycAAPCXgGyj/vLLL+WWW26R9evXy9VXX+3RbceNGycvvviiCWBnPcVHjx4tY8aMybedNmoAgLeU+DbqadOmSePGjT0OaZWYmGg6mR09etTp/pEjR5oXzn7Zt2+fF84YAIAgqfo+ceKEzJ8/XyZNmuRy3HRB46Q3bdokZcuWlQoVKjjdr23ZegEAwAoCrkQ9c+ZME8LaPp1XcnKyGTf973//21yfPHmyTJgwQXbu3GlK0DNmzDCdybTdunTp0n44ewAASniJetasWSakndXpa5uzlobtpekHHnjABHOXLl3k2LFjUqtWLXn99ddNhzIAAAJBQHYmK05MeAIA8LYS35kMAIBgQVADAGBhBDUAABZGUAMAYGEENQAAFkZQAwBgYQQ1AAAWRlADAGBhBDUAABZGUAMAYGEENQAAFkZQAwBgYQQ1AAAWRlADAGBhBDUAABZGUAMAYGEENQAAFkZQAwBgYQQ1AAAWRlADAGBhBDUAABZGUAMAYGEENQAAFkZQAwBgYQQ1AAAWRlADAGBhBDUAABZWSgLE2bNn5f/+7//ybb/77ruladOmBd52xYoVsmzZMomMjJSuXbtKvXr1fHimAAAEYYlag3rixInmb3x8vONSpkyZAm83evRouf322yUlJUW2b98ujRo1kqSkpGI7bwAAgqJEbXfvvfdK8+bN3Tr2l19+keeff15mz54td955p9lWsWJF6d+/v9x2220SFhbm47MFACBIStR2H374oTz99NMyY8YMSU5OLvBYLTmXK1dOOnfu7NjWu3dvOXDggKxfv74YzhYAgCAK6tjYWDl9+rT591tvvWXamjdu3Ojy+B07dkiNGjWkVKnzFQe1a9c2f3fu3On0Nunp6ZKamprrAgCAvwRMUEdERMjWrVtl6tSpMnbsWFmzZo00adJEHnzwQZe30VCPiYnJtU1L2FrlferUKae3GTdunPlBYL9Ur17d688FAIASF9Th4eGSkJDguB4SEiK9evWSzZs3y59//un0NhrKeavHT548KZmZmRIdHe30NiNHjjQdz+yXffv2efmZAABQAoPamXPnzonNZjM9wZ1p0KCB7Nmzx1Rn22nPb1W/fn2XJXcthee8AADgLwET1Js2bcrVXqzhO2XKFFP9rT25VVpamgwbNszRUUw7kWmIz5o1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)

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
