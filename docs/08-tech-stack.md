# 08 — Tech Stack

## Allowed

- **Node 26 + pnpm 12 + Turborepo** — workspace with `packages/*`
  (`@ubx/desktop`, `universal-brain-engine`).
- **Vite 8 + React 19 + TypeScript** — frontend, strict `tsc -b` build.
- **Tailwind CSS v4 + daisyUI 5** — custom `studio` theme; lucide-react
  icons; zustand stores; react-router-dom v7.
- **Vitest + Testing Library + Playwright** — unit/component tests and
  e2e for the desktop frontend.
- **Tauri 2** — Rust core (`tauri`, `tauri-plugin-dialog`, `sysinfo`,
  `directories`, `serde`, `uuid`).
- **Python ≥3.12 + uv** — engine env managed by `uv` (`uv.lock`,
  dependency-groups); hatchling build backend.
- **pytest + ruff** — engine gates.

## Forbidden

- No Electron or other desktop shells — Tauri only.
- No numpy/pandas in the frontend — heavy numeric work stays in Python;
  `.npy` previews are the only binary crossing the bridge.
- No `conda` — engine envs are uv-only.
- No telemetry, accounts, or network calls from the frontend (CSP:
  `default-src 'self'`).
- No hand-edited files under `assets/**/png/` or `src-tauri/icons/` —
  regenerate via `assets/sync-assets.sh`.
