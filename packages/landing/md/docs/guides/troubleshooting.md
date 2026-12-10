---
order: 6
---

# Troubleshooting

## Engine shows `error` / "Backend unreachable"

The status bar health card reports `starting → ready`; `error` means the worker failed to spawn or crashed.

1. Check `uv` is installed: `uv --version`.
2. Sync the engine manually: `uv sync --project packages/engine`.
3. Run the worker by hand to see the traceback: `uv run --project packages/engine python -m universal_brain_engine.worker`
4. Restart from the UI or `worker_restart` via the status bar.

## `pnpm tauri dev` fails on Linux

Missing system libraries — install the Tauri prerequisites (`libwebkit2gtk-4.1`, `libgtk-3`, `librsvg2`, etc. per [v2.tauri.app/start/prerequisites](https://v2.tauri.app/start/prerequisites/)).

## Port 1420 already in use

The vite dev server uses `strictPort`. Kill the stale process or stop the other `pnpm dev` first.

## Engine method returns "unknown method"

The frontend and engine versions drifted — rebuild both from the same commit: `./scripts/check.sh` runs the full gate.

## `.npy` preview shows nothing

`datasets.preview` decimates to `max_samples` (default 4000). Very long recordings or a narrow `t_start`/`t_end` window can produce few points — widen the window or raise `max_samples`.

## `ubflow` / pipeline commands not found

The CLI ships inside the `universal_brain_flow` package — it is not on PATH unless you installed it. Either run it through uv (`uv run --project packages/pipeline ubflow …`) or `uv tool install` the wheel. See [CLI reference](../pipeline/cli.md).

## Pipeline stage fails with "unknown stage"

Stage names are registered in `universal_brain_flow.stages` — check the [SDK reference](../pipeline/sdk.md) table. Custom stages need `register_stage(name, fn)` in the same process before `Pipeline.run()`.

## Adapter connects but `read()` returns nothing / few channels

- **LSL** — confirm the outlet is actually streaming (`lsl-python`'s `resolve_byprop` in a REPL); marker outlets are a separate stream and won't appear in the data window.
- **OpenBCI** — the board must be on and streaming (board LED); check the serial/WiFi preset matches your hardware revision.
- **BrainFlow** — board type must match the device; `board_shim_id`/port params differ per board. See the per-adapter pages under [Adapters](../adapters/README.md).

All three keep a ~30 s ring buffer — `read(n)` blocks up to `timeout` waiting for samples; raise it if the producer is slow.

## Brain Explorer shows no sensors or surfaces

`sensor_positions` are optional in many formats — EEG caps usually have them, but some recordings carry none. `brain.surfaces` downloads fsaverage5 meshes on first use; check the engine log if the cortex never appears.
