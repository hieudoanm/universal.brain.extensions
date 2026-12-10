# 11 — Deployment

## Local install

```bash
# latest release (no checkout needed)
curl -fsSL https://raw.githubusercontent.com/hieudoanm/universal.brain.extensions/master/scripts/install.sh | bash

# or from a checkout
./scripts/setup.sh               # pnpm install + uv sync
./scripts/install-local.sh       # release build + install (.app/.deb)
./scripts/install-local.sh --skip-build   # reinstall existing bundle
```

## Artifacts

`pnpm --filter @ubx/desktop tauri build` produces, under `packages/desktop/src-tauri/target/release/bundle/`:

- **macOS**: `macos/Universal Brain Studio.app` (+ `.dmg`)
- **Linux**: `debian/*.deb`, `appimage/*`
- Windows bundles when built on Windows.

`install-local.sh` copies the `.app` to `/Applications` (or a given DEST) and `dpkg -i`s the `.deb` on Linux. `install.sh` downloads the matching release asset (`ubx-macos-<arch>.dmg`, `ubx-linux-<arch>.AppImage`, `ubx-windows-<arch>-setup.exe`) from GitHub releases.

## Engine in packaged builds

`engine_dir()` resolves `UBX_ENGINE_DIR` → dev `packages/engine` → bundled `engine` resource. Packaged builds must ship `packages/engine` **and** `packages/contract` (engine path-depends on `../contract` — both are Tauri resources); without `uv` on the target, the worker falls back to `PYTHONPATH` over both `src/` dirs + system python (deps must then be preinstalled — document per-platform requirements when the first packaged release ships).

## Releases

`ci-release.yaml` builds release bundles on non-PR, non-tag events after the check jobs pass: a 6-leg matrix (macOS aarch64/x86_64, Linux x86_64/aarch64, Windows x86_64/aarch64) runs `pnpm tauri build`, renames the bundles to `ubx-<os>-<arch>.<ext>` and uploads them as workflow artifacts; the `python-wheels` job builds wheels/sdists for all uv packages the same way. On `master` the `release` job downloads all artifacts, deletes any existing `latest` release and publishes a new one via `softprops/action-gh-release` with `RELEASE.md` as the body — desktop bundles and Python wheels together, the same assets `install.sh` fetches.

The landing site deploys separately: `ci-landing.yaml` builds the static export and publishes `packages/landing/out` to GitHub Pages on `master`.
