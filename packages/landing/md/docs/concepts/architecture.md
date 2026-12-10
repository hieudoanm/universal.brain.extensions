---
order: 3
---

# Architecture

Part of **Universal Brain Extensions** — open-source tools extending Meta's
[Universal Brain Model](https://aidemos.atmeta.com/universal-brain/blog/).

Studio is local-first: everything runs on the user's machine, no cloud, no
accounts.

```text
┌─────────────────────────────────────────────┐
│ Tauri shell (Rust, src-tauri/)              │
│  - spawns the engine worker                  │
│  - owns filesystem dialogs + binary reads    │
│  - forwards engine events to the webview     │
└──────────────┬──────────────────────────────┘
               │ Tauri commands (invoke)
               │ engine-event (listen)
┌──────────────▼──────────────────────────────┐
│ Webview (React 19 + TS + Vite, packages/     │
│ desktop/src/)                               │
│  - zustand stores, react-router pages        │
│  - three.js / plotly visualisations          │
└──────────────┬──────────────────────────────┘
               │ stdio JSONL
┌──────────────▼──────────────────────────────┐
│ Engine worker (Python, packages/engine)     │
│  uv run python -m universal_brain_engine.worker       │
│  - METHOD dispatch table → universal_brain_engine.*   │
│  - heavy lifting: MNE, numpy, torch, …      │
└─────────────────────────────────────────────┘
```

## Boundaries

- **Rust shell** — process lifecycle, dialogs, file reads, event bridge. No
  neuroscience logic.
- **Webview** — all UI and visualisation; talks to Rust via typed wrappers in
  `src/services/backend.ts` and to the engine only through `engine_call`.
- **Python engine** — the only place scientific code runs. Stateless per call;
  state lives in the project directory on disk.

Long-running work (model downloads, inference, experiments, benchmarks) streams
progress back as engine **events**, not responses — the request returns
immediately or the worker emits `*.progress` events keyed by `job_id`.
