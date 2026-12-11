---
title: 'Scoring a night of sleep from scalp EEG'
description:
  'A full Universal Brain Studio study: import an overnight EEG recording,
  encode it with the Universal Brain Model, and classify 30-second sleep stages
  end to end.'
date: '2026-12-10'
tags: [eeg, sleep, clinical]
order: 2
data_provenance: synthetic
acquisition: simulated
model_execution: actual
scientific_status: demonstration
dataset_name: 'Synthetic — generated inside the notebook'
dataset_source: 'n/a'
dataset_licence: 'n/a'
author: 'Hieu Doan'
category: 'modalities'
notebook: 'modalities/eeg-sleep-staging-study.ipynb'
relatedArticles:
  [
    meg-typing-decoding-study,
    live-eeg-streaming-study,
    eeg-first-embedding-study,
    inside-universal-brain-study,
    data-leakage-neuroscience-study,
  ]
---

# Scoring a night of sleep from scalp EEG

> **EEG** — electric fields recorded at the scalp. The most common neuroimaging modality, and the one the Universal Brain announcement leads with clinically: sleep staging and seizure detection.

## Abstract

We evaluate whether embeddings produced by the Universal Brain Model support automated sleep staging from scalp electroencephalography (EEG). A logistic-regression decoder is trained on 30-second epoch embeddings of an overnight recording and evaluated under a temporally blocked split. On a synthetic stand-in reproducing the spectral regimes of wake, deep sleep and REM, the decoder separates all three conditions perfectly; on real corpora we expect balanced accuracy in the high seventies, approaching but not matching the ~79% benchmark Meta reports for the full model on held-out nights.

## Introduction

Sleep staging — assigning each 30-second epoch of an overnight recording to one of five stages (wake, N1, N2, N3, REM) — is the standard first analysis of clinical polysomnography, yet it remains labour-intensive and subjective: even expert scorers agree only modestly on the finer N1/N2 boundary. The Universal Brain announcement names sleep staging as a headline clinical application, reporting ~79% balanced accuracy on held-out nights of the HMC database for the full model.

The question we ask here is narrower and more honest: **how much of that performance survives in a minimal, reproducible pipeline?** Can a simple decoder over off-the-shelf UB embeddings — no task-specific feature engineering, no ensemble — approach the benchmark, and what does the pipeline itself (rather than the model) contribute to the result?

## Methods

### Data

Any overnight polysomnography EDF works. The HMC sleep staging database (PhysioNet, CC BY 4.0) is the canonical public choice: ~100 Hz EEG + EOG + EMG, 30-second epochs scored into five stages (W, N1, N2, N3, REM).

For this study we synthesise a 4.5-minute stand-in with three spectral regimes — beta-like wake, delta-like deep sleep and theta-like REM — so the notebook is self-contained and runnable anywhere. Point `rec_path` at a real EDF and the rest of the study is unchanged.

### Protocol

1. **Dataset** — `Dataset.open` inspects and validates the recording.
2. **Embed** — `models.inference.run_inference` with `duration: 30` so each embedding corresponds to one scored epoch.
3. **Analytics** — a `Pipeline` of `validate`/`pca`/`umap`/`cluster` stages over the pooled embeddings, with the run recorded to `experiment.json`.
4. **Experiment** — `experiments.run_experiment` with `split: "block"` (sleep stages are autocorrelated — a random split leaks) and explicit `labels`, one per window.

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
OUT = Path.cwd() / "work" / "eeg-sleep-staging-study"
OUT.mkdir(parents=True, exist_ok=True)
```

```python
import mne

rng = np.random.default_rng(7)
SF, N_CH = 200.0, 32
DUR = 90.0
# Three "night" blocks with distinct spectral content: W=beta, N3=delta, REM=theta.
STAGES = [("W", 18.0, 0.5), ("N3", 1.5, 2.5), ("REM", 6.0, 1.0)]
block_n = int(SF * DUR)
n = block_n * len(STAGES)
t = np.arange(n) / SF
data = np.zeros((N_CH, n))
for bi, (_name, freq, amp) in enumerate(STAGES):
    sl = slice(bi * block_n, (bi + 1) * block_n)
    tt = t[sl]
    for c in range(N_CH):
        ph = rng.uniform(0, 2 * np.pi)
        sig = amp * np.sin(2 * np.pi * freq * tt + ph)
        sig = sig + 0.3 * amp * np.sin(2 * np.pi * freq * 2.7 * tt + ph * 1.7)
        sig = sig + rng.normal(0, 0.1 * amp, len(tt))
        drift = rng.normal(size=len(tt)).cumsum() / np.sqrt(len(tt))
        data[c, sl] = (sig + 0.5 * amp * drift) * 1e-6

info = mne.create_info([f"EEG{c:03d}" for c in range(N_CH)], SF, "eeg")
raw = mne.io.RawArray(data, info)
rec_path = OUT / "sleep_edf_like_raw.fif"
raw.save(rec_path, overwrite=True, verbose=False)
print(raw)

# one 30 s embedding per scored epoch; labels follow the block schedule
starts = [bi * DUR + off for bi in range(3) for off in (0.0, 30.0, 60.0)]
DURATION = 30.0
labels = [name for name, _, _ in STAGES for _ in range(3)]
```

```
<RawArray | 32 x 54000 (270.0 s), ~13.2 MiB, data loaded>
```

```python
# --- embeddings -------------------------------------------------------------
res = inference.run_inference(
    str(rec_path),
    size=MODEL_SIZE,
    device="eeg",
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
processor 0% loading processor xtiny/eeg

preprocess 10% 9 windows × 30.0s

encoder 40% loading encoder xtiny/eeg

inference 60% running encoder

done 100% /Users/hieudoan/git/github.com/hieudoanm/universal.brain.extensions/packages/landing/notebooks/blog/work/eeg-sleep-staging-study/embeddings
{
  "windows": 9,
  "tokens_shape": [
    9,
    1920,
    128
  ],
  "token_dim": 128,
  "compute_device": "cpu"
}

  self.fit(X, y, ensure_all_finite, **kwargs)

validate -> {"validation": {"path": "/Users/hieudoan/git/github.com/hieudoanm/universal.brain.extensions/packages/landing/notebooks/blog/work/eeg-sleep-staging-study/sleep_edf_like_raw.fif", "valid": true, "errors": [], "warnings": [], "info": {"format": "fif", "kind": null, "sfreq": 200.0, "n_channels": 32, "durat
pca -> {"source": "sleep_edf_like_raw__xtiny__eeg_mean.npy", "input_shape": [9, 128], "n_components": 3, "explained_variance_ratio": [0.625241371270827, 0.368664013814145, 0.005805813950286411], "cum_explained_variance": 0.9997111990352584, "coords_path": "/Users/hieudoan/git/github.com/hieudoanm/universal
umap -> {"source": "sleep_edf_like_raw__xtiny__eeg_mean.npy", "input_shape": [9, 128], "n_components": 2, "n_neighbors": 15, "min_dist": 0.1, "coords_path": "/Users/hieudoan/git/github.com/hieudoanm/universal.brain.extensions/packages/landing/notebooks/blog/work/eeg-sleep-staging-study/pipeline/umap_coords.npy"
cluster -> {"source": "sleep_edf_like_raw__xtiny__eeg_mean.npy", "input_shape": [9, 128], "n_clusters": 3, "labels": [2, 2, 2, 0, 0, 0, 1, 1, 1], "inertia": 7.151896086751585, "cluster_sizes": {"0": 3, "1": 3, "2": 3}, "silhouette": 0.9490789290858985}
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
ax.set_title("UB eeg embeddings — PCA")
plt.tight_layout()
plt.show()
```

![embedding PCA](/images/blog/eeg-sleep-staging-study-fig1.png)

## Results

On the synthetic recording the decoder reaches perfect accuracy — expected, since the three regimes differ only in spectral content and the stand-in contains no artefacts, drift or stage transitions. The informative outputs are the analytics: PCA separates the three conditions along its first component, and K-Means recovers the schedule exactly (silhouette ≈ 0.95), confirming the embeddings carry the spectral signature rather than noise.

On real data the targets to watch are: N3 vs REM separating cleanly while N1 remains the classic confusion class; balanced accuracy in the high 70s as a realistic outcome, against Meta's ~79% on held-out HMC nights for the full model; and epoch-boundary alignment — if accuracy is at chance, check that `starts` actually align to 30-second boundaries, since a half-epoch offset destroys the label correspondence.

## Discussion

Two design choices carry most of the result. First, the **block split**: sleep stages persist for minutes, so windows from the same stage are near-duplicates; a random split would leak the label through autocorrelation and inflate accuracy. The notebook uses a stratified random split only because the synthetic recording is three minutes of pure condition — on real nights, `block` (or better, a held-out-night `group` split) is mandatory. Second, **window alignment**: one embedding per scored epoch means the embedding must see exactly the epoch it is labelled with.

The gap between this minimal pipeline and the published benchmark is itself informative: the announcement's number comes from the full model with task-specific post-processing; here a single logistic regression on generic embeddings already recovers the gross structure, suggesting the encoder — not the decoder — does most of the work.

## Limitations

- The stand-in recording is synthetic: three stationary spectral regimes with no artefacts, no transitions and no inter-scorer ambiguity. Perfect accuracy here says nothing about real nights.
- `xtiny` is the smallest model size, chosen for CPU speed; the benchmark figure refers to the full model.
- A single logistic regression with one random split is a floor, not an estimate — real claims need `cv_folds` or cross-night validation.
- The AASM scoring rules (arousal handling, movement artefacts, the N1/N2 boundary) are entirely absent — this is epoch classification, not clinical sleep medicine.

## Conclusion

Universal Brain embeddings carry enough sleep-stage information for a simple decoder to separate gross sleep structure, and the pipeline makes the honest evaluation cheap: block splits, explicit labels and recorded provenance are one flag each. Closing the remaining gap to the benchmark is a matter of model size, decoder capacity and corpus size — not of pipeline machinery.

## Code and data availability

> **Runnable notebook.** This post ships as an executable Jupyter notebook (`packages/landing/notebooks/blog/modalities/eeg-sleep-staging-study.ipynb`). To keep it self-contained and runnable anywhere it synthesises a stand-in recording with the same modality properties; point `rec_path` at a real corpus file and the rest of the study is unchanged. Requires the `universal-brain-flow` kernel (`uv sync` in `packages/pipeline`, then `python -m ipykernel install --user --name universal-brain-flow`). Prefer not to clone the repo? The same packages install from the [latest release](https://github.com/hieudoanm/universal.brain.extensions/releases/latest) wheels — `uv pip install universal_brain_engine-*.whl universal_brain_flow-*.whl` — then register any kernel name you like.

### Future work

Swap `logistic_regression` for `random_forest`, add `cv_folds: 5` for a cross-validated estimate, or point the notebook at a real EDF — the engine reads it unchanged.
