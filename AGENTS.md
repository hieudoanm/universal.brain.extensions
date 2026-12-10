# AGENTS.md — universal.brain.extensions

Universal Brain Extensions: open-source extensions for Meta's Universal Brain Model — **Studio** (`packages/desktop`, Tauri 2 + React + Rust desktop workstation), **Pipeline** (`packages/pipeline`, `universal_brain_flow` SDK + `ubflow` CLI) and **Engine** (`packages/engine`, `universal_brain_engine`, uv-managed Python). pnpm workspace + Turborepo; the marketing/docs site lives in `packages/landing`.

## Layout

| Path                 | What it is                                                                                                                                    |
| -------------------- | --------------------------------------------------------------------------------------------------------------------------------------------- |
| `packages/desktop`   | `@ubx/desktop` — Tauri app. React 19 + TS + Vite frontend in `src/`, Rust shell in `src-tauri/`, Playwright e2e in `e2e/`.                    |
| `packages/engine`    | `universal_brain_engine` — Python scientific backend managed by `uv`; stdio JSONL worker spawned by the shell.                                |
| `packages/pipeline`  | `universal_brain_flow` — scientific SDK + `ubflow` CLI; thin orchestration over `universal_brain_engine` engine functions.                    |
| `packages/contract`  | `universal_brain_contract` — shared neural-data types (`StreamChunk`/`Event`) + `RingBuffer`; numpy-only, depended on by engine and adapters. |
| `packages/adapters`  | `universal_brain_{lsl,openbci,brainflow}` — live EEG acquisition adapters (`Source` interface + `read_chunk()` → `StreamChunk`).              |
| `packages/landing`   | `@ubx/landing` — Next.js 16 static-export site (downloads + docs). See its `AGENTS.md`.                                                       |
| `docs/`              | Product/architecture spec (00–13). Not rendered — the landing `/docs` routes read `packages/landing/md/docs/`.                                |
| `assets/`            | Branding SVG sources + rasterise/sync scripts.                                                                                                |
| `scripts/`           | `setup.sh` (bootstrap), `check.sh` (all local gates), `install.sh` (release download, curl-friendly), `install-local.sh` (build + install).   |
| `.github/workflows/` | `ci-release.yaml` (desktop checks + bundles + releases, Python wheels) and `ci-landing.yaml` (Pages).                                         |

## Commands

```bash
./scripts/setup.sh     # pnpm install + uv sync — run once
pnpm install
pnpm dev               # desktop frontend only (vite, :1420)
pnpm tauri dev         # full desktop app (Rust shell + engine)
pnpm build             # desktop frontend build (tsc + vite)
pnpm landing:dev       # landing dev server
pnpm landing:build     # static export → packages/landing/out
pnpm lint && pnpm typecheck && pnpm test && pnpm format
./scripts/check.sh     # every local gate CI runs (JS + Rust + Python)
pnpm --filter @ubx/desktop e2e   # Playwright e2e (needs `pnpm exec playwright install chromium` once)
```

Engine only:

```bash
cd packages/engine
uv run pytest                        # tests
uv run python -m universal_brain_engine.worker # stdio JSONL worker
```

## Conventions

- pnpm workspace (`packages/*`, `@ubx/*` names) + Turborepo; commit messages are Conventional Commits (commitlint via Husky, lint-staged runs prettier).
- Node `26.15.0` (`.nvmrc`), pnpm `12.26.0` (`packageManager`).
- **Engine protocol**: the Rust shell spawns `uv run --project packages/engine python -m universal_brain_engine.worker` and speaks newline-delimited JSON — requests `{"id","method","params"}`, responses `{"id","result"|"error"}`, events `{"event":{"type","data"}}` forwarded to the webview as the `engine-event` Tauri event. Keep the protocol stable; the frontend depends on it.
- Frontend state via zustand; 3D via @react-three/fiber; charts via plotly.
- `packages/landing` is a static export — no server features or API routes (the `force-static` search-index route is the exception); `basePath` is `/universal.brain.extensions` in production.
- Landing `src/components/molecules/` files are byte-identical across all `hieudoanm/*/packages/landing` repos — pass content via props, do not fork.
- Rust: `cargo fmt`/`clippy -D warnings`/`test` must stay clean — CI enforces.
- Python: `ruff check` clean; tests via `uv run pytest` in `packages/engine`.
- `packages/desktop` tests: vitest + jsdom + Testing Library — `*.test.ts(x)` under `src/`; mock `@tauri-apps/api/*` and `services/backend` in tests.
- `packages/desktop` e2e: Playwright against the Vite dev server with the Tauri IPC bridge mocked in `e2e/tauri-mock.js` (loaded via `addInitScript`). Use the helpers in `e2e/fixtures.ts` (`mockProjects`, `mockEngineCall`, …) to stub backend responses; `window.__UBX_E2E__.emitEvent` can push engine events into the UI.
- Do not commit secrets, `target/`, `.venv`, or engine data artifacts.

## Validation

`./scripts/check.sh` green (pnpm build + cargo fmt/clippy/test + ruff/pytest), plus `pnpm --filter @ubx/landing build` for landing changes.
