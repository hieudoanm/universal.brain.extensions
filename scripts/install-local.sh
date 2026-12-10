#!/usr/bin/env bash
# Build (unless --skip-build) and install Universal Brain Studio from this
# checkout. For installing a prebuilt GitHub release, use scripts/install.sh
# (also runnable via curl).
#
#   ./scripts/install-local.sh              # build + install
#   ./scripts/install-local.sh --skip-build # install the existing bundle
#   ./scripts/install-local.sh /tmp/ubx     # install to a custom location
#
# macOS:   copies the .app bundle (default /Applications)
# Linux:   installs the .deb via dpkg (default system install)
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DESKTOP_DIR="$REPO_ROOT/packages/desktop"
BUNDLE_DIR="$DESKTOP_DIR/src-tauri/target/release/bundle"
APP_NAME="Universal Brain Studio.app"

SKIP_BUILD=0
DEST=""
for arg in "$@"; do
  case "$arg" in
    --skip-build) SKIP_BUILD=1 ;;
    -h|--help)
      sed -n '2,11p' "$0"; exit 0 ;;
    --*) echo "Unknown flag: $arg" >&2; exit 1 ;;
    *) [ -z "$DEST" ] && DEST="$arg" || { echo "Unexpected argument: $arg" >&2; exit 1; } ;;
  esac
done

ts() { date '+%Y-%m-%dT%H:%M:%S%z'; }
log()  { printf '[%s] [INFO ] %s\n' "$(ts)" "$*"; }
die()  { printf '[%s] [ERROR] %s\n' "$(ts)" "$*" >&2; exit 1; }

OS="$(uname -s)"

if [ "$SKIP_BUILD" -eq 0 ]; then
  log "building release bundle (this takes a while)"
  pnpm --dir "$REPO_ROOT" --filter @ubx/desktop tauri build
else
  log "skipping build (--skip-build)"
fi

case "$OS" in
  Darwin)
    APP="$BUNDLE_DIR/macos/$APP_NAME"
    [ -d "$APP" ] || die "bundle not found: $APP (run without --skip-build)"
    DEST="${DEST:-/Applications}"
    mkdir -p "$DEST"
    rsync -a --delete "$APP" "$DEST/"
    log "installed $APP_NAME -> $DEST/$APP_NAME"
    ;;
  Linux)
    DEB="$(ls "$BUNDLE_DIR"/debian/*.deb 2>/dev/null | head -1 || true)"
    [ -n "$DEB" ] || die "no .deb in $BUNDLE_DIR/debian (run without --skip-build)"
    sudo dpkg -i "$DEB"
    log "installed $DEB"
    ;;
  *)
    die "unsupported OS: $OS (build artifacts are in $BUNDLE_DIR)"
    ;;
esac
