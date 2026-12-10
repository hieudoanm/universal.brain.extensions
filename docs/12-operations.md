# 12 — Operations

## Dev workflow

```bash
./scripts/setup.sh     # once: pnpm install + uv sync
pnpm dev               # vite dev server (:1420)
pnpm tauri dev         # full app with Rust shell + engine worker
./scripts/check.sh     # all gates before committing
```

## Debugging

- **Worker won't start**: check `worker_health` in the status bar;
  first `uv run` may take up to 120 s resolving the env. Verify
  `uv` is on `PATH` — the Rust side falls back to system python +
  `PYTHONPATH` silently, which fails if engine deps aren't installed.
- **Engine errors**: they arrive as `engine-event` / job `failed`
  states; reproduce directly with
  `uv run --project packages/engine python -m universal_brain_engine.worker`
  and send `{"id":1,"method":"health","params":{}}` on stdin.
- **Blank window / CSP issues**: `connect-src`/`img-src` are locked to
  `'self'` + `ipc:` — no remote assets; serve previews from local files.
- **Stale icons/branding**: never edit `src-tauri/icons/` or
  `public/*.png` by hand — edit `assets/branding/svg/` and run
  `assets/svg-to-png.sh && assets/sync-assets.sh`.

## Known sharp edges

- `read_binary_file` is `.npy`-only by design — extend the allowlist
  deliberately, not ad hoc.
- `datasets.preview` decimates server-side; requesting
  `max_samples` too high on long recordings is slow — keep UI defaults
  ≤ 4000.
- `ProjectStore` paths are canonicalised at creation; moving a project
  folder externally breaks `root_path` until re-opened.
- Pipeline: `ubflow experiment compare a.json b.json` is the fastest way
  to diff two `experiment.json` records; stages fail atomically — the
  record is written with `status: "failed"` + `error` before exit.
- Adapters need real hardware to exercise end-to-end; CI covers them
  via faked SDKs. `ubci-list` prints the OpenBCI board presets without
  opening a device.

## Security

- CSP forbids remote connections; file dialogs and binary reads are the
  only filesystem surface — keep command allowlists tight.
- Engine runs with user privileges; project `root_path` is trusted
  input from the UI but should still be validated before writes.
