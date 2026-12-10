# 08 — Tech Stack

## Allowed

- **Node 26 + pnpm 12 + Turborepo** — workspace with `packages/*` (`@ubx/desktop`, `@ubx/landing`).
- **Vite 8 + React 19 + TypeScript** — frontend, strict `tsc -b` build.
- **Tailwind CSS v4 + daisyUI 5** — custom `studio` theme; lucide-react icons; zustand stores; react-router-dom v7.
- **Vitest + Testing Library + Playwright** — unit/component tests, e2e (mocked-IPC specs + numbered workspace screenshots) and the `app-screenshot` Xvfb job for desktop; Vitest + 80% coverage gate for landing.
- **Next.js 16 static export** — landing site only (`output: "export"`, no server routes beyond the `force-static` search index).
- **Tauri 2** — Rust core (`tauri`, `tauri-plugin-dialog`, `sysinfo`, `directories`, `serde`, `uuid`).
- **Python 3.15.2 + uv** — pinned by `.python-version` (repo root and each package) and `requires-python = "==3.15.2"`; one `uv` project per package (`packages/{contract,engine,pipeline,adapters/*}`): contract/engine/pipeline are hatchling, adapters are `universal_brain_{lsl,openbci,brainflow}`, contract is `universal_brain_contract` (numpy-only shared types).
- **pytest + ruff** — gates for contract, engine, pipeline and adapters; engine/pipeline/adapters also enforce `--cov-fail-under=80` in `check.sh` and CI.
- **Click** — `ubflow` CLI framework in `packages/pipeline`.

## Forbidden

- No Electron or other desktop shells — Tauri only.
- No numpy/pandas in the frontend — heavy numeric work stays in Python; `.npy` previews are the only binary crossing the bridge.
- No `conda` — engine envs are uv-only.
- No telemetry, accounts, or network calls from the frontend (CSP: `default-src 'self'`).
- No hand-edited files under `assets/**/png/` or `src-tauri/icons/` — regenerate via `assets/sync-assets.sh`.
