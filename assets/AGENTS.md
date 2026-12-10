# AGENTS.md — assets

Branding source files and the rasterise/sync pipeline for the desktop app.

## Layout

```text
assets/
├── svg-to-png.sh   # */svg/*.svg → */png/*.png (rsvg-convert or magick)
├── sync-assets.sh  # branding → packages/desktop/public + src-tauri/icons
│                   #              + packages/landing/public (logo/favicon/og)
└── branding/
    ├── svg/        # logo.svg, favicon.svg, og.svg — the sources of truth
    └── png/        # generated rasters (do not hand-edit)
```

## Conventions

- The mark is Meta blue `#0082FB` rounded square with the `FaBrain` glyph
  (path taken from `react-icons/fa`) knocked out as a transparent cutout.
  `logo.svg` is that mark, used on the site; `favicon.svg` keeps the same
  tile with a solid white brain for legibility at small sizes and is the
  source for favicons **and** the Tauri icon set. `og.svg` follows the
  aidemos universal-brain page style: dark stage, particle-brain motif.
- Edit the SVGs, then run `./svg-to-png.sh && ./sync-assets.sh`. Never edit
  `packages/desktop/public/*` or `src-tauri/icons/*` by hand — they are
  generated.
- `sync-assets.sh` regenerates the full Tauri icon set (icon.png, NxN,
  Square*Logo, StoreLogo, .ico, .icns via `iconutil`).
