# 13 — Use-case coverage matrix & gap analysis

Evidence-based audit of what Universal Brain Extensions (UBX) actually delivers versus what Meta's Universal Brain Model and NeuralBench cover. Sources: `facebookresearch/universal-brain` README, `neuroai` NeuralBench docs (fetched 2026-12-10), and the current codebase.

## 1. What Universal Brain actually provides

Official surface (`universal_brain` pip package, v0.1.1 — already a pinned engine dependency):

- `load_processor(size, device=)` / `load_encoder(size, device=)`.
- Devices: `eeg`, `meg`, `ieeg`, `fnirs`, `fmri` (+ stimulus tower, not used).
- Sizes: `xtiny` 1.6M, `tiny` 5.3M, `small` 21M, `base` 85M params.
- Input contract: `processor(path, starts, duration)` → `x` `(windows, channels, samples)` + `channel_positions` (MNI305 metres for EEG/MEG; head-frame ×4.348 for iEEG; fs_LR CIFTI order for fMRI; source–detector midpoint for fNIRS), optional `channel_regions` / `channel_types`.
- Per-device requirements (from README): EEG/MEG 200 Hz, 8 s windows, 0.5 s/channel token; iEEG 500 Hz, 8 s; fMRI 1 Hz, 16 s (5 s post-stimulus); fNIRS 5 Hz, 16 s. Official preprocessing (band-pass, notch, robust scaling) lives **inside** the processor — UBX correctly does not reimplement it.
- Output: token tensor `(windows, channels×patches, dim)` — **token-level representations are available**, mean-pooling is only a downstream choice.
- Weights: CC BY-NC 4.0 (non-commercial) — a licensing constraint for any shipped product.

What UB does **not** provide: trained task heads. Every NeuralBench task is a downstream probe (linear probe / fine-tune) trained per task by the evaluation harness (`neuralbench` package). UBX's `experiments.run` is exactly that role — sklearn probes over embeddings.

## 2. NeuralBench task inventory vs UBX status

NeuralBench: 74 scored tasks (Signal tasks reported but unscored) across EEG 35, MEG 24, iEEG 27, fMRI 26, fNIRS 20, plus EMG/ECG outside the benchmarks. UBX cannot run `neuralbench` itself (no harness integration), but its pipeline covers the _generic_ version of most tasks: embed → labels → probe → metrics.

| Task family (examples)                                                       | Modality           | UBX path today                                                                         | Status                                                                                                                                   |
| ---------------------------------------------------------------------------- | ------------------ | -------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------- |
| Motor imagery / execution decoding                                           | EEG, iEEG          | fetch dataset → preprocess → embed → `experiments.run`                                 | Partial — works on any recording w/ event labels; no Motor-Imagery-specific dataset fetcher                                              |
| Sleep staging / arousal / onset                                              | EEG                | MNE `sleep_physionet` fetcher exists; events→labels; block split                       | Partial — no hypnogram-specific label alignment beyond event overlap                                                                     |
| Seizure / clinical event detection                                           | EEG, iEEG          | same generic path                                                                      | Partial — event labels via `label_source="events"` only if annotations exist in file                                                     |
| SSVEP / c-VEP / N170 / P300 / N400 / MMN / LRP / ERN / N2pc (ERP components) | EEG                | embed → probe                                                                          | Partial — window→event policies exist (`event_policy`: onset/overlap/nearest/majority); epoch-centred windowing still missing            |
| Speech / language / sentence / word / phoneme decoding                       | EEG, MEG, iEEG     | embed → probe/regression                                                               | Missing — needs text-aligned labels and sequence models; sklearn probes on pooled embeddings are weak for sequences                      |
| Image / video / auditory stimulus decoding                                   | all                | embed → classification                                                                 | Partial — needs stimulus labels per window; feasible where events mark stimulus onset                                                    |
| Age / sex / reaction-time / workload regression                              | EEG, iEEG          | `experiments.run` regression path (r2/mae/rmse)                                        | Supported generically — needs per-window or per-recording scalar labels                                                                  |
| Typing / cursor / pose decoding                                              | iEEG, EMG-adjacent | regression/classification                                                              | Missing — needs continuous kinematic labels + sequence decoding, not window probes                                                       |
| Cross-subject generalisation                                                 | all                | `split="group"` + `cv_folds` → `StratifiedGroupKFold`/`GroupKFold` + `embargo_windows` | Partial — group-aware CV landed; per-subject IDs still can't flow from live adapters into `groups`                                       |
| fMRI volumetric / CIFTI tasks                                                | fMRI               | `device="fmri"` inference exists                                                       | Partial — CIFTI axis order now handled in inspect/preview (`_cifti_axes`); UB fmri path still unverified end-to-end (no checkpoint test) |
| fNIRS tasks                                                                  | fNIRS              | `device="fnirs"`                                                                       | Missing — no fNIRS fetcher; channel_positions contract (HbO/HbR pairs) unverified                                                        |
| EMG / ECG                                                                    | —                  | —                                                                                      | Out of scope (not UB devices)                                                                                                            |

**Honest summary:** UBX supports the _mechanism_ of most NeuralBench-style tasks (embed → label → probe → metric) for EEG-centric workflows with file-based labels. It does not support: sequence/temporal decoding, stimulus-aligned ERP epoching, kinematic regression, CIFTI/fNIRS verified paths, or the `neuralbench` harness itself.

## 3. Phase 2 gap analysis — data contracts & streaming

Required fields vs current state:

| Field                 | Offline (MNE path)                               | Adapters (live)                                                      | Gap                                                        |
| --------------------- | ------------------------------------------------ | -------------------------------------------------------------------- | ---------------------------------------------------------- |
| Signal matrix         | `.npy`/MNE raw → processor                       | `(channels, samples)` f32                                            | OK shape-wise                                              |
| Timestamps            | MNE `raw.times` / `read_chunk` re-zeroed windows | LSL `pull_chunk` timestamps preserved; BrainFlow `None`              | Mostly done — BrainFlow hardware gives no per-sample clock |
| Sampling frequency    | `sfreq` prop                                     | `sfreq` prop; LSL falls back to measured rate when `nominal_srate=0` | OK                                                         |
| Channel names         | MNE info                                         | `channel_names` (LSL real labels, BrainFlow `ch0..N`)                | Done                                                       |
| Channel types         | MNE ch_types                                     | `channel_types` (LSL-derived, else `""`)                             | Done                                                       |
| Physical units        | MNE units                                        | `channel_units` (LSL `ch.unit`, else `None`)                         | Done — missing stays missing                               |
| Events/annotations    | MNE annotations → labels                         | **none** — no marker/event channel (LSL markers = separate stream)   | Missing entirely                                           |
| Recording/subject IDs | file path only                                   | `source_id` on chunks; subject/session `None`                        | Partial — hardware rarely provides subject/session         |
| Session metadata      | minimal sidecar                                  | adapter `metadata` dict (board_id, preset, nominal_srate…)           | Done                                                       |
| Source info           | path                                             | class name only                                                      | Partial                                                    |

Streaming robustness:

- Ring buffer: `RingBuffer` (contract package) — bounded by time horizon → sample cap → chunk cap; `dropped` counter exposed as `dropped_samples` on all sources.
- Lifecycle: `start()`/`stop()` + context manager + `state`/`last_error`/`buffer`; no reconnect/dropout recovery (pump thread exits on exception, state → `error`).
- Timeout: `read()`/`read_chunk(timeout)` return `None` — OK.
- Cancellation: none on the pump; `stream.*` worker calls are per-request threads (a blocking `stream.read` occupies its thread only).
- Back-pressure: bounded ring buffer with counted eviction — OK.

**Phase 2 verdict:** the shared `Source` interface is a good minimal start but discards exactly the metadata Phase 2 says matters (units, types, events, IDs, timestamps). Fixing this is small, high-leverage work that every downstream phase depends on.

## 4. Other verified gaps (from code audit)

- **Experiments**: ~~no GroupKFold/embargo~~ — landed earlier. Now also (Phase 4 correctness): estimators carry explicit task types (`_MODEL_TASKS`) and labels are validated against them — regression models reject non-numeric targets; `label_source="index"` is a deprecated alias of `"synthetic"` and every synthetic run is flagged `synthetic: true` + warning; explicit `labels` accept lists, ndarrays, or `.npy`/text file paths through engine → worker → pipeline → `ubflow experiment run --labels`; event→window assignment is a documented 4-policy system (`majority_overlap` default, `onset`, `overlap`, `nearest`) via `event_policy`; CV never silently falls back — folds reduce to the independent-group count or warn. Models remain logistic_regression, linear_regression, svc, random_forest only.
- **Token-level outputs**: `run_inference` saves `*_tokens.npy` + `*_mean.npy`, but `experiments.run` and all analytics consume only the mean-pooled file. Token-level analysis (temporal dynamics, attention probes) is stored-but-unusable.
- **Real-time**: ~~no acquisition→inference path~~ — `models/stream.py` provides `StreamWindower` + `infer_chunk`, and `models/streaming.py` exposes live sessions over the worker protocol (`stream.adapters/connect/state/read/infer/disconnect`, adapters lazy-imported as optional installs). Verified against installed `universal_brain.processor.Processor`: it accepts `str | Path | mne.io.BaseRaw` (never ndarray); fNIRS/fMRI are file-only and rejected. Channel positions are absent for live chunks unless an `mne.Info` with `loc` is supplied — documented limitation, not hidden.
- **Provenance**: ~~experiment records store params+metrics only~~ — engine experiment records now carry `task`, `synthetic`, `event_policy`, `embargo_windows`, `cv.{kind,requested_folds}`, `embedding` (path+sha256+model meta) and `recording_info`; inference artefacts live in immutable `embeddings/run_<ts>_<id>/` dirs whose `_meta.json` carries a sha256 `manifest`, `created_at`, `universal_brain_version` and an `sfreq_warning` when the recording rate deviates >15% from the modality expectation. Pipeline `experiment.json` adds per-stage `duration_s` and a checksummed `artifacts` manifest; `Pipeline.to_dict`/`from_dict` round-trips configs.
- **Modality coverage**: `MODALITIES` now declares window_s, expected_sfreq, spatial layout, units, preprocessing, input shape and formats per device; `tests/test_modalities.py` covers EEG FIF/EDF (hand-built minimal EDF fixture), MEG/iEEG/fNIRS channel-type classification; NIfTI/CIFTI covered in `test_images.py` incl. flipped-orientation. Still unverified end-to-end: real UB checkpoints per modality (needs downloads).

## 5. Recommended smallest high-impact milestone

**"Rich recording contract + leakage-safe evaluation"** — one milestone, two halves, both prerequisites for everything else:

1. **Typed `Recording`/`StreamWindow` contract** (Phase 2 core): a small dataclass in engine (`datasets/contract.py`) carrying signal, sfreq, channel names/types/units, events, subject/session/source IDs. Adapters populate what the hardware gives (LSL channel labels/units are actually available in the stream info — currently ignored); MNE import fills the rest. ~~Add `dropped_samples` counter~~ — done on `BrainflowSource`/ `LslSource` (`OpenBCISource` inherits); `datasets.inspect` now reports per-channel units + annotations. ~~the typed contract itself~~ — done: `packages/contract` (`StreamChunk`/`Event`/`RingBuffer`, numpy-only) is emitted by all three adapters via `read_chunk()` and by `datasets.recordings.read_chunk()`; LSL preserves timestamps and estimates srate when `nominal_srate=0`. Still missing: subject/session IDs on live streams (hardware rarely provides), overflow callback (counter only).
2. **GroupKFold + embargo in `experiments.run`** (Phase 4 core): ~~replace the bespoke `_split`~~ — done via `StratifiedGroupKFold`/`GroupKFold` for `cv_folds` (the holdout `_split` keeps its block/group/random strategies) and `embargo_windows` for block splits; config is in the experiment JSON. Remaining: subject/session IDs still can't reach `groups` from adapters (needs item 1's contract).

Deferred deliberately: neuralbench harness integration, token-level analytics, fNIRS/CIFTI verification, real-time decode — all depend on the two items above.
