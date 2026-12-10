# universal.brain.extensions — latest build

Universal Brain Extensions: open-source extensions for Meta's Universal Brain
Model — **Studio**, a cross-platform desktop research workstation for
neuroscience ML (Tauri 2 shell + React/TypeScript frontend + managed Python
engine via uv), **Pipeline**, a Python SDK + `ubflow` CLI, and the shared
`universal_brain_engine` scientific backend.

## Download

Install the latest release (downloads the platform installer):

```sh
curl -fsSL https://raw.githubusercontent.com/hieudoanm/universal.brain.extensions/master/scripts/install.sh | bash
```

Or install from source:

```sh
git clone https://github.com/hieudoanm/universal.brain.extensions
cd universal.brain.extensions
./scripts/setup.sh          # pnpm install + uv sync
./scripts/install-local.sh  # release build, then install the bundle
```

`./scripts/install-local.sh` copies the `.app` to `/Applications` on macOS and
runs `dpkg -i` on the `.deb` on Linux (`--skip-build` reuses an existing
bundle, a path argument overrides the install destination).

Prebuilt bundles are produced by `pnpm tauri build` under
`packages/desktop/src-tauri/target/release/bundle/`:

| Platform            | Artifact                                      |
| ------------------- | --------------------------------------------- |
| macOS Apple Silicon | `macos/Universal Brain Studio.app` (+ `.dmg`) |
| Linux x86_64        | `debian/*.deb` / `appimage/*.AppImage`        |
| Windows x86_64      | `nsis/*.exe` / `msi/*.msi`                    |

## Quick start (development)

```sh
pnpm install
pnpm tauri dev      # full desktop app: vite frontend + Rust shell + engine
pnpm dev            # frontend only (vite, http://localhost:1420)
pnpm landing:dev    # docs/downloads site (Next.js)
```

Engine in isolation:

```sh
cd packages/engine
uv run pytest
uv run python -m universal_brain_engine.worker
```

## Repository layout

- `packages/desktop` — Studio, the Tauri app (`@ubx/desktop`): React frontend
  in `src/`, Rust shell in `src-tauri/`
- `packages/engine` — Engine, the Python scientific backend
  (`universal_brain_engine`), managed by uv
- `packages/pipeline` — Pipeline (`universal_brain_flow`): scientific SDK +
  `ubflow` CLI over the engine
- `packages/adapters` — live EEG acquisition adapters
  (`universal_brain_{lsl,openbci,brainflow}`)
- `packages/landing` — Next.js static site: downloads page + `docs/` rendered
  as browsable documentation
- `docs/` — product spec, architecture, API and testing strategy
- `scripts/` — `setup.sh`, `check.sh` (all local gates), `install.sh`
  (release installer, curl-friendly), `install-local.sh` (build + install)

See `AGENTS.md` for contributor conventions and `packages/landing/AGENTS.md`
for the site.
