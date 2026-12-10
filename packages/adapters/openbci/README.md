# universal-brain-adapter-openbci

OpenBCI acquisition adapter for Universal Brain Extensions — named presets
over [BrainFlow](https://brainflow.org)'s OpenBCI board support: Cyton,
Cyton+Daisy, Ganglion and their WiFi variants.

OpenBCI boards are supported by BrainFlow, so this package only maps board
names to BrainFlow board ids and connection defaults — all streaming
behavior (`start`/`stop`/`read`, ring buffer, presets) is inherited from
`universal-brain-adapter-brainflow`. See that package's README for the full
API reference.

## Install

This is a `uv` project. From a clone of the monorepo:

```bash
cd packages/adapters/openbci
uv sync
```

Or as a dependency of your own project:

```toml
# pyproject.toml
dependencies = ["universal-brain-adapter-openbci"]

[tool.uv.sources]
universal-brain-adapter-openbci = { path = "../universal.brain.extensions/packages/adapters/openbci" }
```

This pulls in `universal-brain-adapter-brainflow` automatically (editable
path dep inside the repo). Board firmware/drivers are BrainFlow's concern —
see <https://brainflow.org> for OpenBCI setup.

## Usage

```python
from universal_brain_openbci import OpenBCISource

# USB serial — Cyton (8/16/32 ch depending on Daisy)
with OpenBCISource("cyton", serial_port="/dev/ttyUSB0") as src:
    print(src.sfreq, src.n_channels)
    window = src.read(250)

# WiFi — BrainFlow ip_protocol/ip_address kwargs pass through unchanged
with OpenBCISource("cyton_wifi", ip_protocol=1, ip_address="192.168.6.2") as src:
    ...

# Ganglion — 8 channels, USB serial or Bluetooth
with OpenBCISource("ganglion", serial_port="/dev/ttyUSB1") as src:
    ...
```

`OpenBCISource` **is** a `BrainflowSource` — `sfreq`, `n_channels`,
`channel_names`, `read()`, `start()`/`stop()` and the context manager all
behave identically.

## Supported boards

| Name               | BrainFlow board id | Typical connection        |
| ------------------ | ------------------ | ------------------------- |
| `cyton`            | 0                  | USB serial                |
| `cyton_daisy`      | 2                  | USB serial + Daisy module |
| `cyton_daisy_wifi` | 6                  | WiFi                      |
| `cyton_wifi`       | 5                  | WiFi                      |
| `ganglion`         | 1                  | USB serial / Bluetooth    |
| `ganglion_native`  | 46                 | Native SDK                |
| `ganglion_wifi`    | 4                  | WiFi                      |

`BOARDS` in `universal_brain_openbci.source` is the canonical mapping;
`ubci-list` prints it from the CLI.

## API

### `OpenBCISource(board="cyton", **kwargs)`

- `board` — one of the names above; anything else raises `ValueError`.
- `**kwargs` — forwarded verbatim to `BrainflowSource`:

| Kwarg          | For                                        |
| -------------- | ------------------------------------------ |
| `serial_port`  | USB/serial boards (`/dev/ttyUSB*`, `COM*`) |
| `mac_address`  | Bluetooth boards                           |
| `ip_protocol`  | WiFi protocol selector (board-specific)    |
| `ip_address`   | WiFi board IP                              |
| `ip_port`      | WiFi board port                            |
| `timeout`      | Board connection timeout (s, default 10)   |
| `preset`       | BrainFlow data preset (default EEG)        |
| `poll_samples` | Samples per poll (default 32)              |
| `buffer_s`     | Ring-buffer depth (default 30 s)           |

The exact `ip_protocol`/`ip_port` values are board- and firmware-specific —
check the BrainFlow board documentation.

## Which adapter to use

- **OpenBCI GUI already streaming?** Use `universal-brain-adapter-lsl` — no
  serial handling needed.
- **Headless/direct board access?** This adapter (or `BrainflowSource` with
  the raw `BoardIds` value).
- **Non-OpenBCI BrainFlow board?** `universal-brain-adapter-brainflow`
  directly.

## Testing

```bash
uv run pytest          # 4 tests — board mapping + CLI, no hardware
uv run ruff check .
```

Coverage ≥ 80% enforced (`--cov-fail-under=80` in `check.sh`).

## Limits

- WiFi/Bluetooth params are pass-through and untested without hardware.
- `channel_names` are generic `ch0…chN` (BrainFlow exposes no labels); Cyton
  channel order is fixed by hardware docs.
- Daisy boards report combined channels; aux channels appear in
  `n_channels` depending on the BrainFlow preset.
