---
order: 6
---

# Troubleshooting

## Engine shows `error` / "Backend unreachable"

The status bar health card reports `starting → ready`; `error` means the worker
failed to spawn or crashed.

1. Check `uv` is installed: `uv --version`.
2. Sync the engine manually: `uv sync --project packages/engine`.
3. Run the worker by hand to see the traceback:
   `uv run --project packages/engine python -m universal_brain_engine.worker`
4. Restart from the UI or `worker_restart` via the status bar.

## `pnpm tauri dev` fails on Linux

Missing system libraries — install the Tauri prerequisites (`libwebkit2gtk-4.1`,
`libgtk-3`, `librsvg2`, etc. per
[v2.tauri.app/start/prerequisites](https://v2.tauri.app/start/prerequisites/)).

## Port 1420 already in use

The vite dev server uses `strictPort`. Kill the stale process or stop the other
`pnpm dev` first.

## Engine method returns "unknown method"

The frontend and engine versions drifted — rebuild both from the same commit:
`./scripts/check.sh` runs the full gate.

## `.npy` preview shows nothing

`datasets.preview` decimates to `max_samples` (default 4000). Very long
recordings or a narrow `t_start`/`t_end` window can produce few points — widen
the window or raise `max_samples`.
