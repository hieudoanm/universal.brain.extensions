# 03 — User Stories

## Researcher

- **US-1** As a researcher, I want to create a project for a study so that all its recordings and outputs live under one root folder. _Acceptance_: project appears in the sidebar list and survives restart.
- **US-2** As a researcher, I want to drag/import an MNE-readable recording into my project so that it is catalogued with format, sfreq and channel info without manual conversion. _Acceptance_: `datasets.inspect` returns `RecordingInfo` for the file.
- **US-3** As a researcher, I want to preview a recording's channels quickly so that I can sanity-check data before full analysis. _Acceptance_: `datasets.preview` emits a decimated `.npy` the UI can render without loading the full recording.
- **US-4** As a researcher, I want to see whether the analysis engine is alive and which packages (torch, MNE, …) are installed so that I can diagnose environment problems myself. _Acceptance_: status bar shows worker health and package versions.

## Pipeline user

- **US-7** As a researcher, I want to run the same science headless — `Dataset` + `Pipeline` in a notebook or `ubflow` in a shell — so that experiments are reproducible outside the desktop app. _Acceptance_: `Pipeline([...]).run(path, out)` writes `experiment.json`; `ubflow experiment compare` diffs two runs.
- **US-8** As a researcher, I want to fetch public datasets and preprocess recordings from the CLI so that I don't hand-convert files. _Acceptance_: `ubflow dataset fetchers` lists sources; `ubflow preprocess in.fif out.fif --highpass 0.5` writes a new file.

## Hardware user

- **US-9** As a BCI researcher, I want to stream live EEG from an LSL outlet, an OpenBCI board or any BrainFlow device into `(channels, samples)` windows — or typed `StreamChunk`s with timestamps and channel metadata — so that I can feed real-time decoders. _Acceptance_: `with LslSource(...) as src: src.read(256)` returns the newest window; `src.read_chunk(256)` returns a `StreamChunk`; `ubci-list` prints board presets.

## Reader

- **US-10** As a visitor, I want browsable docs and worked example studies (one per modality) on the site so that I can evaluate the project before installing. _Acceptance_: `/docs` renders the full tree; `/blog` posts map to runnable notebooks.

## Developer

- **US-5** As a developer, I want `scripts/check.sh` to run every gate locally so that CI failures are caught before pushing.
- **US-6** As a developer, I want `scripts/setup.sh` to bootstrap JS and Python deps so that a fresh clone is runnable in one command.
