# assets/

Branding sources for Universal Brain Extensions.

## Layout

```text
assets/
├── branding/
│   ├── svg/    # canonical SVG sources (logo, favicon, og)
│   └── png/    # rendered PNGs — generated, do not edit by hand
├── svg-to-png.sh    # every */svg/*.svg -> sibling */png/*.png (rsvg-convert)
└── sync-assets.sh   # branding -> packages/desktop/public + src-tauri/icons
```

## Brand mark

Meta blue `#0082FB` rounded square with a white brain glyph sourced from the `react-icons` `FaBrain` path. When the mark changes, keep the background colour and rounded-square styling; regenerate PNGs afterwards.

## Regenerate

```bash
assets/svg-to-png.sh     # needs librsvg (brew install librsvg)
assets/sync-assets.sh    # needs rsvg-convert + ImageMagick; iconutil for .icns
```

`sync-assets.sh` copies `logo.svg`/`favicon.svg` into `packages/desktop/public/`, renders `favicon.ico` and `og.png` there, and regenerates the full Tauri icon set in `packages/desktop/src-tauri/icons/` (PNGs, `.ico`, `.icns`).
