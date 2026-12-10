#!/usr/bin/env bash
# Bootstrap a dev environment for Universal Brain Extensions.
#
#   ./scripts/setup.sh
#
# Installs JS deps (pnpm) and syncs the Python engine (uv). Idempotent.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

ts() { date '+%Y-%m-%dT%H:%M:%S%z'; }
log()  { printf '[%s] [INFO ] %s\n' "$(ts)" "$*"; }
warn() { printf '[%s] [WARN ] %s\n' "$(ts)" "$*" >&2; }
die()  { printf '[%s] [ERROR] %s\n' "$(ts)" "$*" >&2; exit 1; }

# --- toolchain checks -------------------------------------------------------

NODE_VERSION="$(cat .nvmrc 2>/dev/null || cat .node-version 2>/dev/null || true)"
if [ -n "$NODE_VERSION" ]; then
  CURRENT_NODE="$(node -v 2>/dev/null | sed 's/^v//')"
  [ "$CURRENT_NODE" = "$NODE_VERSION" ] || \
    warn "node $NODE_VERSION expected (see .nvmrc), found ${CURRENT_NODE:-none}"
fi

command -v pnpm >/dev/null 2>&1 || die "pnpm not found — install via corepack or https://pnpm.io"
command -v uv >/dev/null 2>&1 || die "uv not found — install via https://docs.astral.sh/uv/"

# --- JS workspace ------------------------------------------------------------

log "pnpm install"
pnpm install

# --- Python engine ------------------------------------------------------------

if [ -f packages/engine/pyproject.toml ]; then
  log "uv sync (packages/engine)"
  uv sync --project packages/engine
else
  warn "packages/engine/pyproject.toml not found — skipping engine setup"
fi

log "done — run 'pnpm dev' for the desktop app or 'pnpm tauri dev' for the full shell"
