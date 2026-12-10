# Contributing

Universal Brain Extensions — open-source tools extending Meta's [Universal Brain Model](https://aidemos.atmeta.com/universal-brain/blog/).

## Setup

```bash
./scripts/setup.sh     # pnpm install + uv sync (idempotent)
pnpm install           # installs Husky hooks via the prepare script
```

Toolchain: Node `26.15.0` (`.nvmrc`), pnpm `12.26.0`, `uv` for the Python engine, Rust stable for the Tauri shell.

## Develop

```bash
pnpm tauri dev      # full desktop app (frontend + Rust shell + engine)
pnpm dev            # frontend only (vite → http://localhost:1420)
pnpm landing:dev    # docs/downloads site (Next.js → :3000)
```

## Before committing

```bash
./scripts/check.sh   # every gate CI runs: pnpm build + cargo fmt/clippy/test
                     # + ruff check + pytest
```

Or the JS-only subset:

```bash
pnpm typecheck && pnpm lint && pnpm test && pnpm format:check
```

- Commit messages must follow Conventional Commits (enforced by commitlint).
- Prettier runs on staged files via lint-staged; Tailwind class order is enforced by `prettier-plugin-tailwindcss`.
- `pnpm format` to fix style; don't hand-format around it.

## Where things live

- `packages/desktop` — Tauri app: React/TS frontend in `src/`, Rust shell in `src-tauri/`. Keep `cargo fmt`, `clippy -D warnings` and tests clean.
- `packages/engine` — Python scientific backend (`universal_brain_engine`, uv). The Rust shell spawns it as a stdio JSONL worker; see `README.md` for the protocol. `uv run pytest` must pass; `ruff check` must be clean.
- `packages/pipeline` — `universal_brain_flow` SDK + `ubflow` CLI over the engine. Same rules: `uv run pytest` + `ruff check` clean.
- `packages/contract` — `universal_brain_contract`, the shared neural-data types (`StreamChunk`/`Event`/`RingBuffer`) engine and adapters depend on. Numpy-only, no I/O; `uv run pytest` + `ruff check` clean.
- `packages/adapters` — live EEG acquisition adapters (`universal_brain_{lsl,openbci,brainflow}`), one `uv` project each under `packages/adapters/<name>/`. Tests fake the vendor SDKs — no hardware. `uv run pytest` (≥80% coverage) + `ruff check` clean.
- `packages/landing` — Next.js static-export site (downloads + `docs/`). Must keep `output: "export"` — no server features or API routes.
- `docs/` — product spec (not rendered by the site); the browsable docs in `packages/landing/md/docs/` should be updated when user-facing behaviour or the engine protocol changes.
- `packages/landing/src/components/molecules/` is shared byte-identical with the other `hieudoanm/*` landing repos — pass content via props, don't fork.

## Engine changes

Anything touching the JSONL protocol (methods, events, params) must update both sides — the Python worker and the Rust/webview consumers — plus the protocol section of `README.md`.
