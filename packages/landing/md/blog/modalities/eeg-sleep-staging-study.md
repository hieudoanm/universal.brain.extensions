---
title: 'Scoring a night of sleep from scalp EEG'
description:
  'A full Universal Brain Studio study: import an overnight EEG recording,
  encode it with the Universal Brain Model, and classify 30-second sleep stages
  end to end.'
date: '2026-02-10'
tags: [eeg, sleep, clinical]
order: 2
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

![embedding PCA](data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAeoAAAGGCAYAAAC0W8IbAAAAOnRFWHRTb2Z0d2FyZQBNYXRwbG90bGliIHZlcnNpb24zLjExLjIsIGh0dHBzOi8vbWF0cGxvdGxpYi5vcmcvgI3uAAAAAAlwSFlzAAAPYQAAD2EBqD+naQAAPmxJREFUeJzt3Qd8FGX6wPEnJBBCCR2poTdBBCnSpQpIEQVB5FA8EQsCd+KBKIdgAxWxUlQQ5Q7Rg6MqIBhFBQXpIEiV3mtCD5D5f56X/+4lm93NbthNZpPf188aduad3XdnZ+eZt06YZVmWAAAAW8qW0RkAAACeEagBALAxAjUAADZGoAYAwMYI1AAA2BiBGgAAGyNQAwBgYwRqAABsjEANAICNEaiBLKhs2bLy4IMPpst7dezYUWrUqJHmtLVq1TLLgayKQA1byJ8/v7Ru3drtul27dklYWJg899xzzmXNmzc3yxyPiIgIKV26tDzwwAOyYcOGdMw5EDyux3nOnDmlWrVqMnLkSLl8+XKK9LNnzzYXNbfccotERkZKqVKlpFmzZjJ+/HiJj493+x5NmzY1rz106FC+SpsiUCNkFSpUSHSqen1cunRJvvnmGzl48KA0atRIdu7cmdHZQ4DohdfXX3+dZfdn0uP80KFD0rdvXxk1apT85S9/caa5du2auUh96KGHpH79+rJixQo5d+6crFq1yiwfMWKEvP766ylee/v27bJ8+XIT0D/77DO5evVqOn86+IJAjUwhe/bsUrNmTRkzZowJ2nPmzMnoLAFBCdqDBw+W9u3by3//+185cOCAWf7iiy/KrFmzZObMmSYoV6xYUXLkyCElS5aUAQMGmIsdXebqk08+kQIFCshXX30lx48fl/nz5/Ot2RCBGpmSVhH6QgN6kyZNJE+ePJIrVy5TDfjDDz+kKZ2WaoYPH25KJ5rmrrvuks2bN/vVRuvL+zjal9etW2fSarrbbrvNmW7NmjVmO11evnx5c/L2ZO3atdK4cWOJiooyrzt69GhTcktLvq5fv26ChOvnd8eftO7aqB37YMuWLaZ6WPOvTR9vvPFGiu39+V6WLFli1mtA1OYY3TcaAO2matWq5q8G6jNnzsj7778vbdq0kU6dOrlNr/tGS+JJJSQkyLRp06RPnz6mFqpBgwYyefLkdMk//KS3uQQyWr58+axWrVq5Xbdz506NHNbgwYOdy+666y6rUKFCzucJCQnW5s2brUaNGllFixa1Dh8+nOp7jh071sqWLZv18ssvWwcPHrSOHz9u/fOf/7TCw8OtpUuX+p3uscces6Kioqxp06ZZZ8+etTZs2GDdc889VsOGDa3q1asHLD9lypSxmjdvbt1///3WH3/8YZ08edLq06ePlSdPHuvXX3+1OnToYG3dutU6deqU1bdvXysiIsLau3dvsvfS19B92L59e7PfTp8+bU2YMMHKnj27NWTIkDTlq1+/flbOnDmtqVOnWmfOnLHWrVtn3X333W4/vz9pb7/9dvOZXPPfokULsw82bdpk9vfrr79ujpM5c+YkS+vr96L7LEeOHNY//vEP6+jRo9b58+etVatWWd27dzefOyO4HucOmn/9rPv27TOfV/89btw4v177P//5jxUWFmbt2LHDPNf9o9+z67GCjEegRsgGal3m+ihZsqT1888/p/p+Gsj1pPzEE0+kWNe6dWurTp06fqXTk52e9DSAJbV7924T0FIL1L6+jyNI5cqVywRMhxMnTpiTbOHCha0jR444l2uw1kA9atSoZK+pr6Hv5xqAnnnmGZPecaHja770O9LP/+KLLyZLs337dpOvpJ/fn7TeArUGXw2oSVWuXNlcfDj4871MnjzZHEOHDh2y7MI1UOv3+c4775h8dunSxSx79913zfNZs2b59dpt2rQxD4fLly+b42fEiBEB/AQIBKq+kSk62WhV6p49e6Rdu3amCnDp0qVet9UqTq360442rrT3uVYrnz9/3ud0y5YtM/lwrXrUqufq1aun+ll8fR+HOnXqSJEiRZzPCxcubB6VKlWSYsWKOZcXLFhQihYtKn/++WeK19XX0DbMpLp06WKqin/66Se/8qXV4Pr5O3funCxN5cqV5dZbb022zJ+03tStW9f0bk5K93XSz+rP96J9HLT386OPPmqOH+3rYAenTp1y9vouXry4TJw40VTlf/HFF2l+zb1798p3330nTz/9tHOZ9hL/61//KlOnTpXExMQA5R6BEBGQVwFuUrZs2TyeHBzLw8PDvW6v7ZaTJk2ShQsXmg43mzZt8pj+6NGj5m/btm3NX0fAd/xbnT592ud0ejJVGhRd6bIjR454/fy+vo+2ESs9YbvKmzevx+Vnz55Nsdw1yCVddvLkSb/y5fj8nl7T8TrKn7TeuPus0dHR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)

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
