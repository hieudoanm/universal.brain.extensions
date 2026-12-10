# AGENTS.md — packages/landing

Next.js 16 (App Router) static-export landing page + Tailwind CSS v4 + DaisyUI 5, deployed to GitHub Pages at `https://hieudoanm.github.io/universal.brain.extensions/` (project site — `basePath: "/universal.brain.extensions"`, `assetPrefix` likewise in production).

## Commands

```bash
pnpm install
pnpm run dev      # dev server
pnpm run build    # static export → out/
pnpm run lint
pnpm run typecheck
pnpm run test     # vitest
```

## Structure

- `src/app/layout.tsx` — metadata, fonts, and the global `Navbar`/`Footer`.
- `src/app/page.tsx` — home page content passed to the shared components.
- `src/app/downloads/page.tsx` — release asset links + build-from-source panel. Asset names must match what `pnpm tauri build` produces.
- `src/app/docs/[[...slug]]/page.tsx` — renders the **`md/docs/`** markdown with sidebar, TOC, prev/next.
- `src/app/blog/page.tsx` + `src/app/blog/[slug]/page.tsx` — blog index and post pages rendered from **`md/blog/**/*.md`** grouped by category folder (`platform/`, `modalities/`, `methods/`; slug = filename, URLs unchanged). Frontmatter: `title`, `description`, `date`, `author`, `category`, `tags`, `order`, optional `featured`, `draft`, `notebook`, `relatedArticles`; `readingTime` is computed. Companion notebooks live under **`notebooks/blog/<category>/`** mirroring the post groups; their `work/` output dirs are gitignored (`notebooks/**/work/`).
- `src/app/api/search-index/route.ts` — static JSON search index for `DocsSearch` (exported as a static file by `output: "export"`).
- `src/components/molecules/` — shared components (`Navbar`, `Hero`, `Features`, `CTA`, `Footer`, `SectionHead`, `Terminal`, `ThemeToggle`, `DocsSearch`). These files are **byte-identical across all `hieudoanm/*/packages/landing` repos** (only the theme names in `ThemeToggle` differ per repo) — do not fork them; pass content via props instead.
- `src/components/templates/` — `DownloadsTemplate` + `DetailsAutoClose`.
- `src/lib/docs.ts` — markdown loader for `md/docs/`: frontmatter (`title`, `order`), heading ids, relative `.md` link rewriting, GitHub alert boxes; exports `renderBodyHtml` shared with the blog.
- `src/lib/blog.ts` — blog loader for `md/blog/` (recursive; slug = filename).
- `src/lib/sections.ts` — docs sidebar grouping (section = top-level folder in `md/docs/`).
- `src/app/globals.css` — Tailwind v4 imports + the custom DaisyUI `ubx-light`/`ubx-dark` themes (warm-neutral studio palette, Meta-blue primary — kept in sync with the desktop app's `studio` theme).
- `public/` — `favicon.*`, `logo.svg`, `og.png`, `robots.txt`, `llms.txt`, `humans.txt`, served under `/universal.brain.extensions/`.

## Conventions

- Keep `output: "export"` in `next.config.ts` — the site must build to static HTML in `out/`; no server features or API routes (the `force-static` search-index route is the one exception — it exports as a static JSON file).
- `basePath`/`assetPrefix` are `/universal.brain.extensions` in production builds; `next/link` and metadata handle it automatically, raw asset paths must include it (see `LOGO` in `layout.tsx`, `INDEX_URL` in `DocsSearch.tsx`, `BASE_PATH` in `lib/docs.ts`).
- Themes are `data-theme="ubx-light"`/`"ubx-dark"` on `<html>`; the init script in `layout.tsx` must stay in sync with `ThemeToggle`'s storage key (`ubx-theme`) and theme names.
- Fonts: Inter via `next/font`; mono stack for terminal/code only.
- Site content lives in `md/` — `md/docs/` for the docs tree, `md/blog/` for posts. Edit those, not the repo-root `docs/` spec (internal).
- Design follows the "AI unslop" rules: no filler badges, monospace only for code/commands, real-looking output in demos.
- Raster assets are rendered from the SVG sources with `rsvg-convert`/`magick` — regenerate via the repo-root `assets/svg-to-png.sh` + `assets/sync-assets.sh` when SVGs change.

## Validation

`pnpm run lint` + `pnpm run typecheck` + `pnpm run test` + `pnpm run build` (static export must produce `out/`).

<!-- BEGIN:nextjs-agent-rules -->

## This is NOT the Next.js you know

This version has breaking changes — APIs, conventions, and file structure may all differ from your training data. Read the relevant guide in `node_modules/next/dist/docs/` (resolved from this file's directory; in monorepos the `next` package may not be visible from the repo root) before writing any code. Heed deprecation notices.

This block is written and re-added by `next dev` — verify at `node_modules/next/dist/server/lib/generate-agent-files.js`. Removing it from a diff only re-creates the uncommitted change; committing it with your work keeps the tree clean.

<!-- END:nextjs-agent-rules -->

<!-- BEGIN:nextjs-agent-upgrade -->

## Next.js upgrade reminders

Upgrade reminders emitted by this project's installed Next.js CLI during `next dev` or `next build` are part of the `experimental.agentUpgrade` workflow. Follow these reminders' instructions while respecting user instructions declining upgrades.

<!-- END:nextjs-agent-upgrade -->
