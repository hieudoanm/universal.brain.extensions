# 07 — UI/UX Design

## Shell

`Shell.tsx` composes: `Sidebar` (workspace nav) + routed feature page +
`StatusBar` (engine health, system stats) + `CommandPalette` (global
actions). Routes live in `App.tsx`; unknown workspaces fall back to
`OverviewPage` or `PlaceholderPage`.

## Navigation

Seven workspaces (`NAV_ITEMS`): Overview, Data Explorer, Brain
Explorer, Model Laboratory, Experiment Studio, Visual Analytics,
Research Reports — each with a lucide icon and path. All are
implemented; unknown routes fall back to `OverviewPage` or
`PlaceholderPage`.

## Theming

Tailwind v4 + daisyUI with a custom `studio` theme (`styles.css`):
dark-first warm-neutral surfaces (`base-100 oklch 0.19`), Meta-blue
primary (`#0082FB` ≈ `oklch 0.66 0.18 255`), defined via
`data-theme="studio"` on `<html>`.

## Interaction rules

- Long-running work is job-based: UI subscribes to `jobStore`, never
  blocks on engine calls.
- Native dialogs (open project, pick recording) go through Tauri
  commands, not `<input type=file>`.
- Heavy data (recordings, previews) never enters React state raw —
  previews are decimated `.npy` blobs fetched via `read_binary_file`.
