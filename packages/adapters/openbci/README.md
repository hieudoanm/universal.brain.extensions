# universal-brain-adapter-openbci

`universal-brain-adapter-openbci` (`universal_brain_openbci`) is the **OpenBCI acquisition adapter** for [Universal Brain Extensions](https://github.com/hieudoanm/universal.brain.extensions) (UBX) — the open-source extension layer for Meta's Universal Brain Model.

It gives [OpenBCI](https://openbci.com) boards — Cyton, Cyton+Daisy, Ganglion and their WiFi variants — **named, batteries-included presets** over BrainFlow's board support, so you can write `OpenBCISource("cyton", serial_port=…)` instead of looking up `BoardIds.CYTON_BOARD` and remembering which kwargs each board needs.

OpenBCI hardware is supported by [BrainFlow](https://brainflow.org), so this package deliberately contains **no streaming code of its own** — it maps board names to BrainFlow board ids and forwards everything else to [`universal-brain-adapter-brainflow`](../brainflow/). The full API reference (`start`/`stop`/`read`, ring buffer, `dropped_samples`, …) lives in that README; this one covers what's specific to OpenBCI.

## Features

- **Seven named board presets** — `"cyton"`, `"cyton_daisy"`, `"cyton_daisy_wifi"`, `"cyton_wifi"`, `"ganglion"`, `"ganglion_native"`, `"ganglion_wifi"` — no `BoardIds` lookup needed.
- **Board-name validation** — an unknown name raises `ValueError` listing the valid choices, instead of a cryptic BrainFlow error later.
- **Full `BrainflowSource` API** — `OpenBCISource` _is_ a `BrainflowSource` subclass; `read()`, `sfreq`, `n_channels`, `channel_names`, `channel_units`, `dropped_samples`, context-manager support all behave identically.
- **`board_name` recorded** — the resolved preset name is stored on the instance for logging/provenance.
- **`ubci-list` CLI** — prints every supported board name and its BrainFlow board id, useful for scripting and docs.

![OpenBCI adapter architecture](../../../assets/diagrams/png/05-adapter-openbci.png)

- **Zero duplicated streaming logic** — connection params pass through to BrainFlow verbatim; board-specific knowledge stays in BrainFlow's docs.

## Requirements

- Python ≥ 3.12
- `universal-brain-adapter-brainflow` (pulled automatically — see Install)
- `brainflow==5.24.0` underneath, plus board drivers/firmware — BrainFlow's concern, see <https://brainflow.org> for OpenBCI setup
- Physical board or the [OpenBCI GUI](https://github.com/OpenBCI/OpenBCI_GUI) for the LSL path (see "Which adapter" below)

## Install

### From the monorepo (development)

```bash
git clone https://github.com/hieudoanm/universal.brain.extensions
cd universal.brain.extensions/packages/adapters/openbci
uv sync
```

### As a dependency of your own project

```toml
# pyproject.toml
dependencies = ["universal-brain-adapter-openbci"]

[tool.uv.sources]
universal-brain-adapter-openbci = { path = "/path/to/universal.brain.extensions/packages/adapters/openbci" }
```

```bash
uv sync
```

This pulls in `universal-brain-adapter-brainflow` automatically — inside the monorepo it's an editable path dependency (`../brainflow`); outside it, point both `tool.uv.sources` entries at your checkout, or install the brainflow wheel first and let the openbci package resolve from your index.

## Quickstart

```python
from universal_brain_openbci import OpenBCISource

# USB serial — Cyton (8 ch, 16/32 with Daisy)
with OpenBCISource("cyton", serial_port="/dev/ttyUSB0") as src:
    print(src.board_name)  # 'cyton'
    print(src.sfreq)  # e.g. 250.0
    print(src.n_channels)  # depends on board + preset
    window = src.read(250)  # newest (channels, <=250) float32 window
```

List supported boards from the shell:

```bash
ubci-list
# cyton                board_id=0
# cyton_daisy          board_id=2
# cyton_daisy_wifi     board_id=6
# cyton_wifi           board_id=5
# ganglion             board_id=1
# ganglion_native      board_id=46
# ganglion_wifi        board_id=4
```

## Supported boards

| Name               | BrainFlow board id | Channels (typical) | Connection                        |
| ------------------ | ------------------ | ------------------ | --------------------------------- |
| `cyton`            | 0                  | 8 (16/32 w/ Daisy) | USB serial                        |
| `cyton_daisy`      | 2                  | 16/32              | USB serial + Daisy module         |
| `cyton_daisy_wifi` | 6                  | 16/32              | WiFi                              |
| `cyton_wifi`       | 5                  | 8                  | WiFi                              |
| `ganglion`         | 1                  | 4/8                | USB serial / Bluetooth            |
| `ganglion_native`  | 46                 | 4/8                | Native SDK (not BrainFlow stream) |
| `ganglion_wifi`    | 4                  | 4/8                | WiFi                              |

`BOARDS` in `universal_brain_openbci.source` is the canonical mapping — `ubci-list` prints it, and adding a board is one dict entry plus a test assertion.

Channel count and sampling rate depend on the board **and** the BrainFlow `preset` — always read `src.sfreq`/`src.n_channels` after `start()`.

## API reference

### `OpenBCISource(board="cyton", **kwargs)`

| Argument   | Type  | Default   | Meaning                                                |
| ---------- | ----- | --------- | ------------------------------------------------------ |
| `board`    | `str` | `"cyton"` | One of the names in the table above; else `ValueError` |
| `**kwargs` | —     | —         | Forwarded verbatim to `BrainflowSource` (below)        |

Everything `BrainflowSource` accepts works unchanged:

| Kwarg          | Type    | Default | For                                        |
| -------------- | ------- | ------- | ------------------------------------------ |
| `serial_port`  | `str`   | `None`  | USB/serial boards (`/dev/ttyUSB*`, `COM*`) |
| `mac_address`  | `str`   | `None`  | Bluetooth boards                           |
| `ip_protocol`  | `int`   | `None`  | WiFi protocol selector (board-specific)    |
| `ip_address`   | `str`   | `None`  | WiFi board IP                              |
| `ip_port`      | `str`   | `None`  | WiFi board port                            |
| `timeout`      | `float` | `10.0`  | Board connection timeout (s)               |
| `preset`       | `int`   | `0`     | BrainFlow data preset (`0` = EEG)          |
| `poll_samples` | `int`   | `32`    | Samples per `get_board_data` poll          |
| `buffer_s`     | `float` | `30.0`  | Ring-buffer depth in seconds               |

The exact `ip_protocol`/`ip_port` values are board- and firmware-specific — check the BrainFlow board documentation before assuming a WiFi board will connect.

### Inherited API (identical to `BrainflowSource`)

`start()`, `stop()`, `read(n_samples=None, timeout=1.0)`, `read_chunk(...)` (returns a `StreamChunk`), context manager, and properties `sfreq`, `n_channels`, `channel_names`, `channel_types`, `channel_units` (`[None, …]` — BrainFlow exposes no units), `channel_types` (`["", …]`), `dropped_samples`, `state`, `last_error`, `board_id`, `preset`. See the [BrainFlow adapter README](../brainflow/) for full semantics — including the `(channels, samples)` float32 contract, newest-window `read()`, and overflow accounting.

## Connection examples

```python
# USB serial — most common for bench setups
OpenBCISource("cyton", serial_port="/dev/ttyUSB0")

# Daisy chained for 32 channels
OpenBCISource("cyton_daisy", serial_port="/dev/ttyUSB0")

# WiFi — ip_protocol value is board/firmware specific (see BrainFlow docs)
OpenBCISource("cyton_wifi", ip_protocol=1, ip_address="192.168.6.2")
OpenBCISource("cyton_daisy_wifi", ip_protocol=2, ip_address="192.168.6.3")

# Ganglion over Bluetooth
OpenBCISource("ganglion", mac_address="XX:XX:XX:XX:XX:XX")
```

## Which adapter should I use?

| Situation                                        | Adapter                                                                  |
| ------------------------------------------------ | ------------------------------------------------------------------------ |
| OpenBCI GUI already streaming over LSL           | [`universal-brain-adapter-lsl`](../lsl/) — no serial handling            |
| Headless/direct board access, OpenBCI hardware   | **This package**                                                         |
| Non-OpenBCI BrainFlow board (Muse, Emotiv, …)    | [`universal-brain-adapter-brainflow`](../brainflow/) with raw `BoardIds` |
| Any other LSL stream (FieldTrip, LabRecorder, …) | [`universal-brain-adapter-lsl`](../lsl/)                                 |

Rule of thumb: **LSL when software is already streaming, this adapter when you own the serial/WiFi connection, brainflow adapter for everything else BrainFlow supports.**

## How it works

```
OpenBCISource("cyton", serial_port=…)
  → BOARDS["cyton"] → BoardIds.CYTON_BOARD (0)
  → BrainflowSource.__init__(board_id, **kwargs)
      → BrainFlowInputParams populated from serial/mac/ip kwargs
  → start(): BoardShim.prepare_session → start_stream → pump thread
      (identical internals to the brainflow adapter — see its README)
```

There is intentionally no OpenBCI-specific streaming code: BrainFlow owns the board protocol, this package owns the naming.

## Platform notes

- **Linux** — serial boards appear as `/dev/ttyUSB*` or `/dev/ttyACM*`; WiFi boards need the board's IP (usually `192.168.6.x` for OpenBCI WiFi).
- **macOS** — FTDI serial boards may need the VCP driver; WiFi boards work once the board's access point is joined.
- **Windows** — COM ports (`COM3`); run BrainFlow's board setup first.
- **Daisy modules** — must be physically chained and powered; BrainFlow reports combined channels automatically.

## Testing

```bash
cd packages/adapters/openbci
uv run pytest          # board mapping + CLI — no hardware needed
uv run ruff check .
```

Tests assert every `BOARDS` entry maps to the right `BoardIds` value, `ValueError` on unknown names, `board_name` recording, and `ubci-list` output. Coverage ≥ 80% is enforced (`--cov-fail-under=80` in `scripts/check.sh`).

## Limits and known gaps

- **No real-hardware tests** — serial paths, WiFi/Bluetooth params and board presets are unverified against physical devices.
- `channel_names` are generic `ch0…chN` — BrainFlow exposes no electrode labels; channel order is fixed by board documentation.
- `channel_units` is `[None, …]` — BrainFlow reports no physical units; assume device-appropriate scaling (typically µV).
- **No timestamps, no auto-reconnect** — same contract limits as the brainflow adapter (see its README).
- `ganglion_native` uses BrainFlow's native SDK path rather than the serial/WiFi stream — behavior may differ subtly; prefer `ganglion` or `ganglion_wifi` unless you specifically need it.

## Links

- Repo: <https://github.com/hieudoanm/universal.brain.extensions>
- Docs site (adapter guides): `/docs/adapters/openbci/` on the project site
- OpenBCI: <https://openbci.com> · BrainFlow board docs:
  <https://brainflow.readthedocs.io>
- Sibling adapters: [`universal-brain-adapter-brainflow`](../brainflow/), [`universal-brain-adapter-lsl`](../lsl/)
