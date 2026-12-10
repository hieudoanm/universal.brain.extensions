---
order: 1
---

# Installation

Part of **Universal Brain Extensions** — open-source tools extending Meta's [Universal Brain Model](https://aidemos.atmeta.com/universal-brain/blog/).

## Prebuilt app

Release bundles are produced by `pnpm tauri build` under `packages/desktop/src-tauri/target/release/bundle/`:

| Platform            | Artifact                                   |
| ------------------- | ------------------------------------------ |
| macOS Apple Silicon | `macos/Universal Brain Studio.app` (+ dmg) |
| Linux               | `debian/*.deb` or `appimage/*.AppImage`    |
| Windows             | `nsis/*.exe` or `msi/*.msi`                |

## Install from source

Requirements: Node `26.15.0` (`.nvmrc`), pnpm `12.26.0`, `uv`, Rust stable, Tauri system dependencies (webkit2gtk on Linux, Xcode CLT on macOS).

```bash
# latest release (no checkout needed)
curl -fsSL https://raw.githubusercontent.com/hieudoanm/universal.brain.extensions/master/scripts/install.sh | bash

# or build from source
git clone https://github.com/hieudoanm/universal.brain.extensions
cd universal.brain.extensions
./scripts/setup.sh         # pnpm install + uv sync
./scripts/install-local.sh # release build, then install the bundle
```

`./scripts/install-local.sh` copies the `.app` to `/Applications` on macOS and runs `dpkg -i` on the `.deb` on Linux. Pass `--skip-build` to reuse an existing bundle, or a path to install elsewhere.

## Pipeline (SDK + CLI)

The Pipeline extension needs no desktop build — install the release wheels with `uv`:

```bash
uv venv && source .venv/bin/activate
uv pip install \
  https://github.com/hieudoanm/universal.brain.extensions/releases/latest/download/universal_brain_contract-0.0.1-py3-none-any.whl \
  https://github.com/hieudoanm/universal.brain.extensions/releases/latest/download/universal_brain_engine-0.0.1-py3-none-any.whl \
  https://github.com/hieudoanm/universal.brain.extensions/releases/latest/download/universal_brain_flow-0.0.1-py3-none-any.whl
ubflow --help
```

Wheel filenames are versioned — check the [latest release](https://github.com/hieudoanm/universal.brain.extensions/releases/latest) for current names. To hack on the source instead, `cd packages/pipeline && uv sync` installs it with the engine as a path dependency.

See the [Pipelines docs](../pipeline/README.md) for the SDK and CLI reference.

## License

UBX code is MIT. The Universal Brain model weights are **CC BY-NC 4.0** (non-commercial research use) — downloaded on demand from Hugging Face when you run inference or benchmarks.
