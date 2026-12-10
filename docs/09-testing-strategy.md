# 09 — Testing Strategy

## Gates (`scripts/check.sh`)

| Layer    | Command                                                                                       | Covers                   |
| -------- | --------------------------------------------------------------------------------------------- | ------------------------ |
| JS build | `pnpm build` (turbo: tsc + vite for desktop, Next export for landing)                         | typecheck + bundles      |
| JS tests | `pnpm test` (vitest; landing enforces ≥80% coverage thresholds)                               | unit/component tests     |
| Rust     | `cargo fmt --check`, `clippy -D warnings`, `cargo test`                                       | style, lints, unit tests |
| Engine   | `ruff check`, `pytest` with `--cov-fail-under=80`                                             | lint + unit tests        |
| Pipeline | `ruff check` + `ruff format --check`, `pytest --cov=universal_brain_flow --cov-fail-under=80` | SDK + CLI                |
| Adapters | per-package `ruff check` + `pytest --cov --cov-fail-under=80`                                 | acquisition sources      |

`check.sh` must pass before merge; `ci-release.yaml` mirrors these gates in CI (frontend, e2e, rust, engine, pipeline, adapters jobs) and `ci-landing.yaml` gates the site (lint, typecheck, vitest coverage, static build).

## Additional suites

- **Frontend unit/component**: vitest + jsdom + Testing Library — `*.test.ts(x)` under `packages/desktop/src/`; run with `pnpm --filter @ubx/desktop test`.
- **E2E**: Playwright against the vite dev server with the Tauri IPC mocked (`packages/desktop/e2e/`); run with `pnpm --filter @ubx/desktop e2e` after `playwright install chromium`. `e2e/screenshots.spec.ts` writes numbered workspace screenshots to `packages/desktop/screenshots/` (gitignored); CI uploads them as the `desktop-screenshots` artifact.
- **Real-app screenshot**: `scripts/app-screenshot.sh` runs `pnpm tauri dev` under Xvfb and captures the native window; the `app-screenshot` CI job uploads it as `desktop-app-screenshot`.

## Current coverage

- **Engine**: `packages/engine/tests/` — `test_worker.py` JSON-RPC roundtrips plus per-domain suites (`test_recordings*`, `test_models`, `test_embeddings`, `test_experiments*`, `test_benchmarks`, `test_reports`, `test_system`, `test_images`).
- **Pipeline**: `packages/pipeline/tests/` — SDK stages (embed stubbed, needs checkpoint) + `ubflow` CLI coverage.
- **Contract**: `packages/contract/tests/` — `StreamChunk`/`Event` validation + `RingBuffer` eviction tests.
- **Adapters**: `packages/adapters/*/tests/` — vendor SDKs (`pylsl`, `BoardShim`) faked; real hardware paths untested.
- **Rust**: compiles clean under `clippy -D warnings`; no unit tests yet.
- **Frontend**: vitest covers stores, `services/` wrappers and feature pages; e2e covers workspace smoke paths with mocked IPC.
- **Landing**: vitest over `src/lib`, molecules, templates and routes; `md/` content is exercised indirectly through `docs.ts`/`blog.ts` tests.

## Conventions

- Engine tests are plain pytest functions using `capsys` to capture the worker's stdout protocol — no fixtures beyond that.
- When adding an engine method, add a `worker.METHODS` entry **and** a `test_worker.py` case for its happy path and error path, plus a row in `packages/landing/md/docs/api-reference/engine-methods.md`.
