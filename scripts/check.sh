#!/usr/bin/env bash
# Run every local quality gate — the same checks CI runs.
#
#   ./scripts/check.sh
#
# JS:    pnpm build (turbo: tsc + vite / next export) + pnpm test (vitest).
# Rust:  cargo fmt --check, clippy -D warnings, test (src-tauri crate).
# Python: ruff check + pytest in packages/engine (via uv).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

ts() { date '+%Y-%m-%dT%H:%M:%S%z'; }
log()  { printf '[%s] [INFO ] %s\n' "$(ts)" "$*"; }
die()  { printf '[%s] [ERROR] %s\n' "$(ts)" "$*" >&2; exit 1; }

FAILED=()

step() { printf '\n[%s] [STEP ] %s\n' "$(ts)" "$*"; }

run() {
  local name="$1"; shift
  step "$name"
  if "$@"; then
    log "PASS $name"
  else
    log "FAIL $name"
    FAILED+=("$name")
  fi
}

# --- JS / frontend ------------------------------------------------------------

run "pnpm build" pnpm build
run "pnpm test" pnpm test

# --- Rust / Tauri -------------------------------------------------------------

TAURI_DIR="packages/desktop/src-tauri"
if [ -f "$TAURI_DIR/Cargo.toml" ]; then
  run "cargo fmt --check" cargo fmt --manifest-path "$TAURI_DIR/Cargo.toml" -- --check
  run "cargo clippy" cargo clippy --manifest-path "$TAURI_DIR/Cargo.toml" --all-targets -- -D warnings
  run "cargo test" cargo test --manifest-path "$TAURI_DIR/Cargo.toml"
else
  log "SKIP rust checks — $TAURI_DIR/Cargo.toml not found"
fi

# --- Python engine ------------------------------------------------------------

ENGINE_DIR="packages/engine"
if [ -f "$ENGINE_DIR/pyproject.toml" ]; then
  run "ruff check" uv run --project "$ENGINE_DIR" ruff check "$ENGINE_DIR"
  run "pytest" uv run --project "$ENGINE_DIR" pytest "$ENGINE_DIR/tests" -q
else
  log "SKIP python checks — $ENGINE_DIR/pyproject.toml not found"
fi

# --- Python pipeline -----------------------------------------------------------

PIPELINE_DIR="packages/pipeline"
if [ -f "$PIPELINE_DIR/pyproject.toml" ]; then
  run "pipeline ruff check" uv run --project "$PIPELINE_DIR" ruff check "$PIPELINE_DIR/src" "$PIPELINE_DIR/tests"
  run "pipeline pytest" uv run --project "$PIPELINE_DIR" python -m pytest "$PIPELINE_DIR/tests" -q
else
  log "SKIP python pipeline checks — $PIPELINE_DIR/pyproject.toml not found"
fi

# --- Python adapters -----------------------------------------------------------

for ADAPTER_DIR in packages/adapters/*/; do
  if [ -f "${ADAPTER_DIR}pyproject.toml" ]; then
    name="adapter $(basename "$ADAPTER_DIR")"
    run "$name ruff" uv run --project "$ADAPTER_DIR" ruff check "$ADAPTER_DIR"
    run "$name pytest" uv run --project "$ADAPTER_DIR" python -m pytest "$ADAPTER_DIR/tests" -q --cov="$ADAPTER_DIR/src" --cov-fail-under=80
  fi
done

CONTRACT_DIR="packages/contract"
if [ -f "$CONTRACT_DIR/pyproject.toml" ]; then
  run "contract ruff" uv run --project "$CONTRACT_DIR" ruff check "$CONTRACT_DIR"
  run "contract pytest" uv run --project "$CONTRACT_DIR" python -m pytest "$CONTRACT_DIR/tests" -q
fi

# --- summary -------------------------------------------------------------------

printf '\n'
if [ "${#FAILED[@]}" -eq 0 ]; then
  log "all checks passed"
else
  die "failed: ${FAILED[*]}"
fi
