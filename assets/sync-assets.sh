#!/usr/bin/env bash
# Sync canonical branding SVGs into the desktop app.
#
#   assets/branding/svg/logo.svg   -> packages/desktop/public/logo.svg
#   assets/branding/svg/favicon.svg-> packages/desktop/public/favicon.svg + favicon.ico
#   assets/branding/svg/og.svg     -> packages/desktop/public/og.png (1200x630)
#                                  + packages/landing/public/{logo,favicon,og}*
#   assets/branding/svg/favicon.svg-> packages/desktop/src-tauri/icons/* (full Tauri set;
#                                    favicon.svg keeps the opaque tile app icons need)
#
# Requires rsvg-convert (librsvg) and magick (ImageMagick); iconutil (macOS)
# for icon.icns — skipped with a warning on other platforms.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BRANDING_SVG="$REPO_ROOT/assets/branding/svg"
PUBLIC_DIR="$REPO_ROOT/packages/desktop/public"
ICONS_DIR="$REPO_ROOT/packages/desktop/src-tauri/icons"

command -v rsvg-convert >/dev/null 2>&1 || {
  echo "rsvg-convert is required but not installed" >&2
  echo "  macOS:  brew install librsvg" >&2
  exit 1
}
command -v magick >/dev/null 2>&1 || {
  echo "magick is required but not installed" >&2
  echo "  macOS:  brew install imagemagick" >&2
  exit 1
}

mkdir -p "$PUBLIC_DIR" "$ICONS_DIR"

cp "$BRANDING_SVG/logo.svg" "$PUBLIC_DIR/logo.svg"
cp "$BRANDING_SVG/favicon.svg" "$PUBLIC_DIR/favicon.svg"
echo "copied logo.svg + favicon.svg -> $PUBLIC_DIR"

magick -background none "$PUBLIC_DIR/favicon.svg" \
  \( -clone 0 -resize 16x16 \) \
  \( -clone 0 -resize 32x32 \) \
  \( -clone 0 -resize 48x48 \) \
  \( -clone 0 -resize 256x256 \) \
  -delete 0 "$PUBLIC_DIR/favicon.ico"
echo "rendered $PUBLIC_DIR/favicon.ico (16/32/48/256)"

rsvg-convert -w 1200 -h 630 -o "$PUBLIC_DIR/og.png" "$BRANDING_SVG/og.svg"

# Landing site gets the same branding: logo mark, favicon set, og image.
LANDING_PUBLIC="$REPO_ROOT/packages/landing/public"
mkdir -p "$LANDING_PUBLIC"
cp "$BRANDING_SVG/logo.svg" "$LANDING_PUBLIC/logo.svg"
cp "$BRANDING_SVG/favicon.svg" "$LANDING_PUBLIC/favicon.svg"
cp "$PUBLIC_DIR/favicon.ico" "$LANDING_PUBLIC/favicon.ico"
cp "$PUBLIC_DIR/og.png" "$LANDING_PUBLIC/og.png"
echo "synced branding -> $LANDING_PUBLIC"

# Tauri icon set — every PNG in src-tauri/icons plus icon.ico/icon.icns.
rsvg-convert -w 1024 -h 1024 -o "$ICONS_DIR/icon.png" "$BRANDING_SVG/favicon.svg"
for size in 32 64 128 256 512; do
  rsvg-convert -w "$size" -h "$size" -o "$ICONS_DIR/${size}x${size}.png" "$BRANDING_SVG/favicon.svg"
done
rsvg-convert -w 256 -h 256 -o "$ICONS_DIR/128x128@2x.png" "$BRANDING_SVG/favicon.svg"

# Windows Store / MSIX logos referenced by existing configs.
for size in 30 44 71 89 107 142 150 284 310; do
  rsvg-convert -w "$size" -h "$size" -o "$ICONS_DIR/Square${size}x${size}Logo.png" "$BRANDING_SVG/favicon.svg"
done
rsvg-convert -w 50 -h 50 -o "$ICONS_DIR/StoreLogo.png" "$BRANDING_SVG/favicon.svg"

magick -background none "$BRANDING_SVG/favicon.svg" \
  \( -clone 0 -resize 16x16 \) \
  \( -clone 0 -resize 32x32 \) \
  \( -clone 0 -resize 48x48 \) \
  \( -clone 0 -resize 256x256 \) \
  -delete 0 "$ICONS_DIR/icon.ico"
echo "rendered $ICONS_DIR/icon.ico"

if command -v iconutil >/dev/null 2>&1; then
  ICONSET="$(mktemp -d)/icon.iconset"
  mkdir -p "$ICONSET"
  for spec in "16 icon_16x16" "32 icon_16x16@2x" "32 icon_32x32" "64 icon_32x32@2x" \
              "128 icon_128x128" "256 icon_128x128@2x" "256 icon_256x256" \
              "512 icon_256x256@2x" "512 icon_512x512" "1024 icon_512x512@2x"; do
    set -- $spec
    rsvg-convert -w "$1" -h "$1" -o "$ICONSET/$2.png" "$BRANDING_SVG/favicon.svg"
  done
  iconutil -c icns "$ICONSET" -o "$ICONS_DIR/icon.icns"
  rm -rf "$(dirname "$ICONSET")"
  echo "rendered $ICONS_DIR/icon.icns"
else
  echo "note: iconutil not found — icon.icns left unchanged" >&2
fi
