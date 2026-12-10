#!/usr/bin/env bash
# Install Universal Brain Studio from the latest GitHub release.
#
#   curl -fsSL https://raw.githubusercontent.com/hieudoanm/universal.brain.extensions/master/scripts/install.sh | bash
#   ./scripts/install.sh [DEST_DIR]
#
# Downloads the platform installer into DEST_DIR (default ~/Downloads).
# To build and install from a local checkout, use scripts/install-local.sh.
set -euo pipefail

BASE_URL="https://github.com/hieudoanm/universal.brain.extensions/releases/download/latest"

ts() { date '+%Y-%m-%dT%H:%M:%S%z'; }

log()   { printf '[%s] [INFO ] %s\n' "$(ts)" "$*"; }
warn()  { printf '[%s] [WARN ] %s\n' "$(ts)" "$*" >&2; }
error() { printf '[%s] [ERROR] %s\n' "$(ts)" "$*" >&2; }
die()   { error "$*"; exit 1; }

usage() {
  cat <<'EOF'
Usage: install.sh [DEST_DIR]

  Downloads the Universal Brain Studio installer for this platform from the
  latest GitHub release into DEST_DIR (default ~/Downloads):

    macOS   ubx-macos-<arch>.dmg
    Linux   ubx-linux-<arch>.AppImage
    Windows ubx-windows-<arch>-setup.exe

Run via curl:
  curl -fsSL https://raw.githubusercontent.com/hieudoanm/universal.brain.extensions/master/scripts/install.sh | bash
EOF
  exit "${1:-0}"
}

DEST="$HOME/Downloads"
for arg in "$@"; do
  case "$arg" in
    -h|--help) usage 0 ;;
    --*)       die "Unknown flag: $arg" ;;
    *)         [ "$DEST" = "$HOME/Downloads" ] && DEST="$arg" || die "Unexpected argument: $arg" ;;
  esac
done

case "$(uname -s)" in
  Linux*)                 OS=linux ;;
  Darwin*)                OS=macos ;;
  MINGW*|MSYS*|CYGWIN*)   OS=windows ;;
  *)                      die "Unsupported OS: $(uname -s)" ;;
esac
ARCH="$(uname -m)"
case "$ARCH" in
  x86_64 | amd64)  ARCH="x86_64" ;;
  arm64 | aarch64) ARCH="aarch64" ;;
esac
log "Detected OS: $OS ($ARCH)"

asset=""
case "$OS/$ARCH" in
  macos/aarch64)   asset="ubx-macos-aarch64.dmg" ;;
  macos/x86_64)    asset="ubx-macos-x86_64.dmg" ;;
  linux/x86_64)    asset="ubx-linux-x86_64.AppImage" ;;
  linux/aarch64)   asset="ubx-linux-aarch64.AppImage" ;;
  windows/aarch64) asset="ubx-windows-aarch64-setup.exe" ;;
  windows/x86_64)  asset="ubx-windows-x86_64-setup.exe" ;;
  *)               die "No release asset for $OS/$ARCH" ;;
esac

mkdir -p "$DEST"
OUT="$DEST/$asset"
log "Downloading $BASE_URL/$asset"
curl -fsSL --retry 3 --retry-delay 2 "$BASE_URL/$asset" -o "$OUT"
chmod +x "$OUT" 2>/dev/null || true
log "Downloaded $(wc -c < "$OUT" | tr -d ' ') bytes -> $OUT"

case "$OS" in
  macos)
    cat <<EOF

Open the disk image and drag "Universal Brain Studio.app" to /Applications:
  open "$OUT"
EOF
    ;;
  linux)
    cat <<EOF

The AppImage is self-contained — run it directly:
  "$OUT"

(If it won't start, install FUSE: sudo apt install fuse)
EOF
    ;;
  windows)
    cat <<EOF

Run the installer:
  "$OUT"
EOF
    ;;
esac
