# 13 — Use-case coverage matrix & gap analysis

Evidence-based audit of what Universal Brain Extensions (UBX) actually
delivers versus what Meta's Universal Brain Model and NeuralBench cover.
Sources: `facebookresearch/universal-brain` README, `neuroai` NeuralBench
docs (fetched 2026-12-10), and the current codebase.

## 1. What Universal Brain actually provides

Official surface (`universal_brain` pip package, v0.1.1 — already a pinned
engine dependency):

- `load_processor(size, device=)` / `load_encoder(size, device=)`.
- Devices: `eeg`, `meg`, `ieeg`, `fnirs`, `fmri` (+ stimulus tower, not used).
- Sizes: `xtiny` 1.6M, `tiny` 5.3M, `small` 21M, `base` 85M params.
- Input contract: `processor(path, starts, duration)` → `x`
  `(windows, channels, samples)` + `channel_positions` (MNI305 metres for
  EEG/MEG; head-frame ×4.348 for iEEG; fs_LR CIFTI order for fMRI;
  source–detector midpoint for fNIRS), optional `channel_regions` /
  `channel_types`.
- Per-device requirements (from README): EEG/MEG 200 Hz, 8 s windows,
  0.5 s/channel token; iEEG 500 Hz, 8 s; fMRI 1 Hz, 16 s (5 s post-stimulus);
  fNIRS 5 Hz, 16 s. Official preprocessing (band-pass, notch, robust
  scaling) lives **inside** the processor — UBX correctly does not
  reimplement it.
- Output: token tensor `(windows, channels×patches, dim)` — **token-level
  representations are available**, mean-pooling is only a downstream choice.
- Weights: CC BY-NC 4.0 (non-commercial) — a licensing constraint for any
  shipped product.

What UB does **not** provide: trained task heads. Every NeuralBench task is
a downstream probe (linear probe / fine-tune) trained per task by the
evaluation harness (`neuralbench` package). UBX's `experiments.run` is
exactly that role — sklearn probes over embeddings.

## 2. NeuralBench task inventory vs UBX status

NeuralBench: 74 scored tasks (Signal tasks reported but unscored) across
EEG 35, MEG 24, iEEG 27, fMRI 26, fNIRS 20, plus EMG/ECG outside the
benchmarks. UBX cannot run `neuralbench` itself (no harness integration),
but its pipeline covers the _generic_ version of most tasks: embed →
labels → probe → metrics.

| Task family (examples)                                                       | Modality           | UBX path today                                                   | Status                                                                                                                          |
| ---------------------------------------------------------------------------- | ------------------ | ---------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------- |
| Motor imagery / execution decoding                                           | EEG, iEEG          | fetch dataset → preprocess → embed → `experiments.run`           | Partial — works on any recording w/ event labels; no Motor-Imagery-specific dataset fetcher                                     |
| Sleep staging / arousal / onset                                              | EEG                | MNE `sleep_physionet` fetcher exists; events→labels; block split | Partial — no hypnogram-specific label alignment beyond event overlap                                                            |
| Seizure / clinical event detection                                           | EEG, iEEG          | same generic path                                                | Partial — event labels via `label_source="events"` only if annotations exist in file                                            |
| SSVEP / c-VEP / N170 / P300 / N400 / MMN / LRP / ERN / N2pc (ERP components) | EEG                | embed → probe                                                    | Partial — needs epoch-level labels; window↔event alignment is coarse (nearest event in window)                                  |
| Speech / language / sentence / word / phoneme decoding                       | EEG, MEG, iEEG     | embed → probe/regression                                         | Missing — needs text-aligned labels and sequence models; sklearn probes on pooled embeddings are weak for sequences             |
| Image / video / auditory stimulus decoding                                   | all                | embed → classification                                           | Partial — needs stimulus labels per window; feasible where events mark stimulus onset                                           |
| Age / sex / reaction-time / workload regression                              | EEG, iEEG          | `experiments.run` regression path (r2/mae/rmse)                  | Supported generically — needs per-window or per-recording scalar labels                                                         |
| Typing / cursor / pose decoding                                              | iEEG, EMG-adjacent | regression/classification                                        | Missing — needs continuous kinematic labels + sequence decoding, not window probes                                              |
| Cross-subject generalisation                                                 | all                | `split="group"`                                                  | Partial — one deterministic group holdout, no GroupKFold/StratifiedGroupKFold, no per-subject CV                                |
| fMRI volumetric / CIFTI tasks                                                | fMRI               | `device="fmri"` inference exists                                 | Partial — engine `datasets` has no CIFTI/NIfTI→UB path verified end-to-end (nibabel imported but untested for UB fMRI contract) |
| fNIRS tasks                                                                  | fNIRS              | `device="fnirs"`                                                 | Missing — no fNIRS fetcher; channel_positions contract (HbO/HbR pairs) unverified                                               |
| EMG / ECG                                                                    | —                  | —                                                                | Out of scope (not UB devices)                                                                                                   |

**Honest summary:** UBX supports the _mechanism_ of most NeuralBench-style
tasks (embed → label → probe → metric) for EEG-centric workflows with
file-based labels. It does not support: sequence/temporal decoding,
stimulus-aligned ERP epoching, kinematic regression, CIFTI/fNIRS verified
paths, or the `neuralbench` harness itself.

## 3. Phase 2 gap analysis — data contracts & streaming

Required fields vs current state:

| Field                 | Offline (MNE path)         | Adapters (live)                                  | Gap                                                                    |
| --------------------- | -------------------------- | ------------------------------------------------ | ---------------------------------------------------------------------- |
| Signal matrix         | `.npy`/MNE raw → processor | `(channels, samples)` f32                        | OK shape-wise                                                          |
| Timestamps            | MNE `raw.times`            | **none** — implicit sample index only            | Missing: no wall-clock or sample-index timestamps returned by `read()` |
| Sampling frequency    | `sfreq` prop               | `sfreq` prop                                     | OK                                                                     |
| Channel names         | MNE info                   | `channel_names` (generic `ch0..N` for BrainFlow) | Partial                                                                |
| Channel types         | MNE ch_types               | **none**                                         | Missing                                                                |
| Physical units        | MNE units                  | **none** (assumed V/µV unknown per board)        | Missing — UB processor scaling assumes device-appropriate units        |
| Events/annotations    | MNE annotations → labels   | **none** — no marker/event channel               | Missing entirely                                                       |
| Recording/subject IDs | file path only             | **none**                                         | Missing                                                                |
| Session metadata      | minimal sidecar            | **none**                                         | Missing                                                                |
| Source info           | path                       | class name only                                  | Partial                                                                |

Streaming robustness:

- Ring buffer: present, ~30 s cap — but **overflow is silent** (`_push`
  drops oldest samples, no counter/flag/callback).
- Lifecycle: `start()`/`stop()` + context manager — OK; no reconnect/
  dropout recovery (pump thread just exits on exception).
- Timeout: `read(timeout)` returns `None` — OK.
- Cancellation: none — no cancel token on blocking reads/pump.
- Back-pressure: none — producer pushes as fast as hardware delivers.

**Phase 2 verdict:** the shared `Source` interface is a good minimal
start but discards exactly the metadata Phase 2 says matters (units,
types, events, IDs, timestamps). Fixing this is small, high-leverage work
that every downstream phase depends on.

## 4. Other verified gaps (from code audit)

- **Experiments**: ~~no GroupKFold/embargo~~ — landed: `cv_folds` now picks
  `StratifiedGroupKFold`/`GroupKFold` when ≥2 groups exist (falls back to
  KFold with a warning), `embargo_windows` drops a gap between block-split
  train/test, both recorded in the experiment JSON. Models remain
  logistic_regression, linear_regression, svc, random_forest only.
- **Token-level outputs**: `run_inference` saves `*_tokens.npy` +
  `*_mean.npy`, but `experiments.run` and all analytics consume only the
  mean-pooled file. Token-level analysis (temporal dynamics, attention
  probes) is stored-but-unusable.
- **Provenance**: experiment records store params+metrics; no dataset
  hash, no UB checkpoint revision recorded.
- **Real-time**: adapters feed nothing — no acquisition→inference path
  exists (Phase 5 untouched). UB's `processor()` takes file paths;
  whether it accepts in-memory arrays needs verification (README shows
  `processor(path, ...)` signature only).

## 5. Recommended smallest high-impact milestone

**"Rich recording contract + leakage-safe evaluation"** — one milestone,
two halves, both prerequisites for everything else:

1. **Typed `Recording`/`StreamWindow` contract** (Phase 2 core): a small
   dataclass in engine (`datasets/contract.py`) carrying signal, sfreq,
   channel names/types/units, events, subject/session/source IDs. Adapters
   populate what the hardware gives (LSL channel labels/units are actually
   available in the stream info — currently ignored); MNE import fills the
   rest. ~~Add `dropped_samples` counter~~ — done on `BrainflowSource`/
   `LslSource` (`OpenBCISource` inherits); `datasets.inspect` now reports
   per-channel units + annotations. Still missing: the typed contract
   itself, timestamps, subject/session IDs, overflow callback. ~1 package
   of work, unblocks Phase 5.
2. **GroupKFold + embargo in `experiments.run`** (Phase 4 core): ~~replace
   the bespoke `_split`~~ — done via `StratifiedGroupKFold`/`GroupKFold` for
   `cv_folds` (the holdout `_split` keeps its block/group/random strategies)
   and `embargo_windows` for block splits; config is in the experiment
   JSON. Remaining: subject/session IDs still can't reach `groups` from
   adapters (needs item 1's contract).

Deferred deliberately: neuralbench harness integration, token-level
analytics, fNIRS/CIFTI verification, real-time decode — all depend on the
two items above.
