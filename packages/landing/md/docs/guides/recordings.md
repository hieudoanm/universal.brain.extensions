---
order: 6
title: Importing recordings
---

# Importing recordings

What the engine can read, how modality is inferred, and how to check a
file before you spend compute on it.

## Supported formats

Recordings are parsed in `universal_brain_engine.datasets.recordings` — the
only file-parser boundary in the engine. Anything MNE reads plus the
NIfTI/CIFTI image family:

| Extension(s)                         | Reader                        | Typical content                              |
| ------------------------------------ | ----------------------------- | -------------------------------------------- |
| `.fif`                               | `mne.io.read_raw_fif`         | MNE-native, BrainVision-converted, most BIDS |
| `.edf`                               | `mne.io.read_raw_edf`         | Clinical EEG, sleep corpora (e.g. Sleep-EDF) |
| `.bdf`                               | `mne.io.read_raw_edf`         | BrainVision binary                           |
| `.vhdr` + `.eeg`/`.dat`              | `mne.io.read_raw_brainvision` | BrainVision header format                    |
| `.set` + `.fdt`/`.mat`               | `mne.io.read_raw_eeglab`      | EEGLAB exports                               |
| `.snirf`                             | `mne.io.read_raw_snirf`       | fNIRS (SNIRF standard)                       |
| `.dtseries.nii[.gz]`                 | nibabel (CIFTI)               | fMRI cortical timeseries                     |
| `.dscalar/.dconn/.dlabel/.thickness` | nibabel (CIFTI)               | fMRI surface statistics                      |
| `.nii`, `.nii.gz`                    | nibabel                       | NIfTI volumes                                |

Formats not in this table are rejected at `datasets.inspect`/`validate`
with a clear error — there is no silent fallback parser.

## Modality detection

The engine maps **channel types**, not filenames, to modalities
(`eeg`/`meg`/`ieeg`/`fnirs`/`fmri`). MNE channel-type fields drive the
classification for signal recordings; image files are classified by their
NIfTI/CIFTI kind. A recording whose channels don't match a supported
modality fails inference with an explicit message rather than producing
meaningless embeddings.

## Inspect before you compute

```python
from universal_brain_engine import datasets

info = datasets.inspect("recording.fif")   # channels, sfreq, duration, events
datasets.validate("recording.fif")         # {valid, errors, info}
```

`inspect` reports sampling rate, channel names/types/units, duration and
annotation events — check these before running inference, especially for
EDF files whose headers are frequently wrong (sampling rate declared as
256 Hz on 200 Hz data is common in the wild). `run_inference` emits an
advisory `sfreq_warning` when the detected rate deviates strongly from the
modality expectation; processors resample internally, so it warns rather
than blocks.

## Annotations and events

MNE annotations become `Event`s usable for `label_source="events"` label
assignment — see [Experiments and validation](../concepts/experiments.md)
for alignment policies. Duration events (e.g. seizure annotations) and
point events (stimulus triggers) are both supported.
