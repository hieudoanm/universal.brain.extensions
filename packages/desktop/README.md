# @ubx/desktop — Studio

The Universal Brain Extensions desktop app: a Tauri 2 shell (Rust) hosting a React 19 / TypeScript / Vite frontend, driving the `universal_brain_engine` Python scientific backend as a stdio JSONL worker.

Part of the [Universal Brain Extensions](../../README.md) monorepo — see the root `AGENTS.md` for workspace conventions and `PROMPT.md` for the product spec.

![Studio architecture](../../assets/diagrams/png/06-studio.png)

## Develop

```bash
pnpm install          # from repo root (pnpm workspace)
pnpm dev              # vite frontend only → http://localhost:1420
pnpm tauri dev        # full app: frontend + Rust shell + engine worker
pnpm build            # tsc -b && vite build → dist/
pnpm test             # vitest unit tests (jsdom + Testing Library)
pnpm e2e              # Playwright e2e (Tauri IPC mocked)
```

Engine in isolation: `cd ../engine && uv run python -m universal_brain_engine.worker`.

## Packaging

```bash
pnpm tauri build   # → src-tauri/target/release/bundle/{dmg,deb,rpm,appimage,msi,exe}
```

CI (`../../.github/workflows/ci-release.yaml`) builds all six OS/arch combos on release and publishes `ubx-*` assets to the `latest` GitHub release; `../../scripts/install.sh` installs them.

## Layout

- `src/` — React frontend: `app/` shell, `features/` workspaces, `stores/` (zustand), `services/backend.ts` (engine IPC), `types/`.
- `src-tauri/` — Rust shell: Tauri commands, engine worker supervisor, filesystem helpers. `cargo fmt`/`clippy -D warnings`/`test` must stay clean.
- `e2e/` — Playwright specs + `tauri-mock.js` IPC stub + `fixtures.ts` helpers.
- `public/` — static assets (favicon, logo, og image — generated from `../../assets/`, do not hand-edit).

See `AGENTS.md` in this directory for contributor conventions.
