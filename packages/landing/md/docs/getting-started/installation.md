---
order: 1
---

# Installation

Part of **Universal Brain Extensions** — open-source tools extending Meta's
[Universal Brain Model](https://aidemos.atmeta.com/universal-brain/blog/).

## Prebuilt app

Release bundles are produced by `pnpm tauri build` under
`packages/desktop/src-tauri/target/release/bundle/`:

| Platform            | Artifact                                   |
| ------------------- | ------------------------------------------ |
| macOS Apple Silicon | `macos/Universal Brain Studio.app` (+ dmg) |
| Linux               | `debian/*.deb` or `appimage/*.AppImage`    |
| Windows             | `nsis/*.exe` or `msi/*.msi`                |

## Install from source

Requirements: Node `26.15.0` (`.nvmrc`), pnpm `12.26.0`, `uv`, Rust stable,
Tauri system dependencies (webkit2gtk on Linux, Xcode CLT on macOS).

```bash
# latest release (no checkout needed)
curl -fsSL https://raw.githubusercontent.com/hieudoanm/universal.brain.extensions/master/scripts/install.sh | bash

# or build from source
git clone https://github.com/hieudoanm/universal.brain.extensions
cd universal.brain.extensions
./scripts/setup.sh         # pnpm install + uv sync
./scripts/install-local.sh # release build, then install the bundle
```

`./scripts/install-local.sh` copies the `.app` to `/Applications` on macOS and
runs `dpkg -i` on the `.deb` on Linux. Pass `--skip-build` to reuse an existing
bundle, or a path to install elsewhere.

## Pipeline (SDK + CLI)

The Pipeline extension needs no desktop build — it installs from source with
`uv`:

```bash
cd packages/pipeline
uv sync
uv run ubflow --help
```

See the [Pipelines docs](../pipeline/README.md) for the SDK and CLI reference.
