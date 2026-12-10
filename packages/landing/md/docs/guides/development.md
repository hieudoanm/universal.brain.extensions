---
order: 4
---

# Development setup

## Bootstrap

```bash
./scripts/setup.sh   # pnpm install + uv sync — idempotent, run once
```

Requires Node `26.15.0`, pnpm `12.26.0`, `uv`, Rust stable and the Tauri system dependencies for your platform.

## Run

```bash
pnpm tauri dev    # full app: vite frontend + Rust shell + Python engine
pnpm dev          # frontend only (vite → http://localhost:1420)
pnpm landing:dev  # docs/downloads site (Next.js → :3000)
```

## Engine in isolation

```bash
cd packages/engine
uv run pytest                              # test suite
uv run python -m universal_brain_engine.worker       # stdio JSONL worker on stdin/stdout
```

Speak JSONL to it by hand for debugging — see [Engine protocol](engine-protocol.md).

## Quality gates

```bash
./scripts/check.sh   # everything CI runs
```

- JS: `pnpm build` (tsc + vite)
- Rust: `cargo fmt --check`, `clippy -D warnings`, `cargo test` in `packages/desktop/src-tauri`
- Python: `ruff check` + `pytest` in each `packages/{contract,engine,pipeline,adapters/*}` project
- Landing: `pnpm --filter @ubx/landing lint typecheck test build`

Git hooks (Husky) run lint-staged (prettier) on commit and commitlint (Conventional Commits) on the commit message.
