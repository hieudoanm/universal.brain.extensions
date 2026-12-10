#!/usr/bin/env bash
# Launch the real Tauri app and capture a screenshot of the window.
#
# Designed for CI (ubuntu-latest under xvfb-run). Requirements:
#   pnpm, cargo/rustc, uv, scrot (or ImageMagick `import`), Tauri system deps.
#
#   xvfb-run -a -s "-screen 0 1600x1000x24" bash scripts/app-screenshot.sh [out.png]
#
# The app is started with `pnpm tauri dev` (vite + debug Rust shell + real
# Python engine worker). SETTLE_SECONDS controls how long we wait after the
# window appears for the engine handshake before capturing.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="${1:-$REPO_ROOT/packages/desktop/screenshots-app/app.png}"
SETTLE_SECONDS="${SETTLE_SECONDS:-45}"
LOG="${TAURI_DEV_LOG:-/tmp/tauri-dev.log}"
BIN_PATTERN='target/debug/universal-brain-studio'

mkdir -p "$(dirname "$OUT")"
cd "$REPO_ROOT/packages/desktop"

echo "==> starting 'pnpm tauri dev' (log: $LOG)"
pnpm tauri dev >"$LOG" 2>&1 &
DEV_PID=$!

cleanup() {
  kill "$DEV_PID" 2>/dev/null || true
  pkill -f "$BIN_PATTERN" 2>/dev/null || true
}
trap cleanup EXIT

# Wait for the compiled app binary to appear (first CI run compiles all deps).
echo "==> waiting for app process (cargo build can take a while)"
for _ in $(seq 1 300); do
  if pgrep -f "$BIN_PATTERN" >/dev/null; then
    break
  fi
  if ! kill -0 "$DEV_PID" 2>/dev/null; then
    echo "!! 'pnpm tauri dev' exited early — last log lines:" >&2
    tail -50 "$LOG" >&2 || true
    exit 1
  fi
  sleep 2
done

if ! pgrep -f "$BIN_PATTERN" >/dev/null; then
  echo "!! app process never appeared — last log lines:" >&2
  tail -50 "$LOG" >&2 || true
  exit 1
fi
echo "==> app is running; settling ${SETTLE_SECONDS}s for engine handshake"
sleep "$SETTLE_SECONDS"

if command -v scrot >/dev/null 2>&1; then
  scrot "$OUT"
elif command -v import >/dev/null 2>&1; then
  import -window root "$OUT"
else
  echo "!! neither scrot nor ImageMagick 'import' found" >&2
  exit 1
fi

echo "==> captured $OUT"
ls -la "$OUT"
