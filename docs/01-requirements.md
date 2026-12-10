# 01 — Requirements

## Functional

- **FR-1** The app must launch a native window with a sidebar workspace
  navigator, a status bar and a command palette.
- **FR-2** Users must be able to create and open projects; each project
  has a `root_path` on disk.
- **FR-3** The app must spawn and supervise a Python engine worker,
  reporting `starting → ready → degraded/stopped/error` health.
- **FR-4** Users must be able to import neuroscience recordings
  (`.fif .edf .bdf .vhdr .vmrk .set .snirf`) into a project and inspect
  them (format, sfreq, channels, duration, bads).
- **FR-5** The engine must stream job events (`job_id`, `type`, `data`)
  so the UI can render progress for long-running work.
- **FR-6** The status bar must show live system stats (CPU, memory, GPU,
  disk, uptime) collected by the Rust core.

## Non-functional

- **NFR-1** The Python worker must never block the UI thread; all
  engine calls are async over stdio JSON-RPC.
- **NFR-2** Engine startup must tolerate a cold `uv` environment
  (first-run resolution allowed up to 120 s).
- **NFR-3** File access commands must be restricted — e.g. binary reads
  are limited to `.npy` files.
- **NFR-4** All commits must pass `scripts/check.sh` (fmt, clippy,
  ruff, pytest, frontend build).
