# AGENTS.md — packages/desktop

`@ubx/desktop` — **Studio**, the Universal Brain Extensions desktop app.
Tauri 2 shell (Rust, `src-tauri/`) + React 19 / TypeScript / Vite frontend
(`src/`) + Playwright e2e (`e2e/`). The scientific work runs in the Python
engine (`packages/engine`, `universal_brain_engine`) which the shell spawns
as a stdio JSONL worker — see the root `AGENTS.md` for the protocol.

## Layout

```text
src/
├── app/         # Shell.tsx — sidebar nav, routing, status bar
├── features/    # one dir per workspace: overview, datasets, brain-explorer,
│                #   models, experiments, analytics, reports
├── stores/      # zustand stores, one per domain (see Conventions)
├── services/    # backend.ts (engineCall/subscribeEngineEvents), npy.ts
├── components/  # charts/, common/, layout/, navigation/
├── types/       # shared TS types mirroring engine payloads
└── test/        # vitest setup
src-tauri/src/
├── commands/    # Tauri command handlers (invoke surface)
├── process/     # worker.rs — spawns + supervises the engine worker
├── filesystem/  # project dir helpers
└── system.rs    # health/stats commands
```

## Commands

```bash
pnpm dev          # vite dev server only (:1420, no Rust/engine)
pnpm build        # tsc -b && vite build → dist/
pnpm test         # vitest run --coverage
pnpm tauri dev    # full app: vite + Rust shell + engine worker
pnpm tauri build  # release bundles → src-tauri/target/release/bundle/
pnpm e2e          # Playwright (needs `pnpm exec playwright install chromium` once)
pnpm e2e:ui       # Playwright UI mode
```

Run `cargo fmt`/`clippy -D warnings`/`test` inside `src-tauri/` — CI enforces.

## Conventions

- **Engine access**: never call the worker directly — use
  `engineCall<T>(method, params)` / `subscribeEngineEvents(handler)` from
  `src/services/backend.ts`. Engine capabilities are new `METHODS` entries in
  `packages/engine/.../worker.py`; keep method/param names stable.
- **Jobs**: long engine calls pass a `job_id` and report progress through
  `jobStore` + `engine-event`s; stores expose `running`/`jobId`/progress
  state, UIs subscribe to stores, never poll.
- **Bulk data**: numeric arrays never cross IPC as JSON — write `.npy`
  artefacts engine-side and read them via the binary-file command
  (`services/npy.ts` decodes them).
- **State**: one zustand store per domain (`projectStore`, `datasetStore`,
  `modelStore`, `experimentStore`, `benchmarkStore`, `visualizationStore`,
  `jobStore`, `applicationStore`); `settingsStore` persists to
  `localStorage` under `ubx-settings`. Server state lives in stores, not
  component state.
- **Stack**: Tailwind v4 + daisyUI `studio` theme; Plotly via
  `plotly.js-dist-min` for charts; `@react-three/fiber`+`drei` for 3D;
  `lucide-react`/`react-icons/pi` for icons.
- **Tests** (`src/**/*.test.{ts,tsx}`, vitest + jsdom + Testing Library):
  mock `@tauri-apps/api/*` and `services/backend`; setup lives in
  `src/test/setup.ts`.
- **E2E** (`e2e/`): Playwright drives the Vite dev server with the Tauri IPC
  bridge stubbed by `e2e/tauri-mock.js` (injected via `addInitScript`). Use
  the helpers in `e2e/fixtures.ts` (`mockProjects`, `mockEngineCall`,
  `mockProjectDialogPath`, `mockRecordingFile`, `mockBinaryFile`). New engine
  methods need a case in `defaultEngineResponse` or pages crash on the `{}`
  fallback; `window.__UBX_E2E__` pushes events/state into the page.
  `e2e/screenshots.spec.ts` captures numbered workspace PNGs to
  `screenshots/` (gitignored) — CI uploads them as `desktop-screenshots`.
- **Env**: `UBX_ENGINE_DIR` overrides the engine project dir (dev escape
  hatch, see `src-tauri/src/process/worker.rs`).

## Validation

`pnpm build` + `pnpm test` + `pnpm e2e` green; repo-root
`./scripts/check.sh` runs every gate CI enforces.
