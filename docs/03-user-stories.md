# 03 — User Stories

## Researcher

- **US-1** As a researcher, I want to create a project for a study so
  that all its recordings and outputs live under one root folder.
  _Acceptance_: project appears in the sidebar list and survives restart.
- **US-2** As a researcher, I want to drag/import an MNE-readable
  recording into my project so that it is catalogued with format, sfreq
  and channel info without manual conversion.
  _Acceptance_: `datasets.inspect` returns `RecordingInfo` for the file.
- **US-3** As a researcher, I want to preview a recording's channels
  quickly so that I can sanity-check data before full analysis.
  _Acceptance_: `datasets.preview` emits a decimated `.npy` the UI can
  render without loading the full recording.
- **US-4** As a researcher, I want to see whether the analysis engine is
  alive and which packages (torch, MNE, …) are installed so that I can
  diagnose environment problems myself.
  _Acceptance_: status bar shows worker health and package versions.

## Developer

- **US-5** As a developer, I want `scripts/check.sh` to run every gate
  locally so that CI failures are caught before pushing.
- **US-6** As a developer, I want `scripts/setup.sh` to bootstrap JS and
  Python deps so that a fresh clone is runnable in one command.
