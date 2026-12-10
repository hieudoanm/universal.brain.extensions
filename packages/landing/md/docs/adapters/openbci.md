---
title: 'OpenBCI adapter'
description:
  'universal-brain-adapter-openbci — named presets for Cyton, Ganglion and WiFi
  OpenBCI boards over BrainFlow.'
order: 13
---

# OpenBCI adapter

`universal-brain-adapter-openbci` (`packages/adapters/openbci`, module `universal_brain_openbci`) wraps [`universal-brain-adapter-brainflow`](brainflow.md) with named presets for OpenBCI hardware — Cyton, Cyton+Daisy, Ganglion and their WiFi variants. OpenBCI boards are supported by BrainFlow, so this package only maps board names to BrainFlow board ids; all streaming behavior lives in the BrainFlow adapter.

## Install

```bash
uv pip install \
  https://github.com/hieudoanm/universal.brain.extensions/releases/latest/download/universal_brain_contract-0.0.1-py3-none-any.whl \
  https://github.com/hieudoanm/universal.brain.extensions/releases/latest/download/universal_brain_adapter_brainflow-0.0.1-py3-none-any.whl \
  https://github.com/hieudoanm/universal.brain.extensions/releases/latest/download/universal_brain_adapter_openbci-0.0.1-py3-none-any.whl
```

(`openbci` depends on the `brainflow` adapter and both depend on `universal-brain-contract` — install all three wheels.) Then connect the board per [BrainFlow's OpenBCI docs](https://brainflow.org) (firmware, drivers, WiFi setup).

## Usage

```python
from universal_brain_openbci import OpenBCISource

# USB serial — Cyton (8/16/32 ch depending on Daisy)
with OpenBCISource("cyton", serial_port="/dev/ttyUSB0") as src:
    window = src.read(250)

# WiFi — pass BrainFlow's ip_protocol/ip_address through unchanged
with OpenBCISource("cyton_wifi", ip_protocol=1, ip_address="192.168.6.2") as src:
    ...

# Ganglion — 8 channels, bluetooth or serial
with OpenBCISource("ganglion", serial_port="/dev/ttyUSB1") as src:
    ...
```

`OpenBCISource` is a `BrainflowSource` subclass — `sfreq`, `n_channels`, `channel_names`, `read()`, `start()`/`stop()` all behave identically (see [BrainFlow adapter](brainflow.md) for the full API).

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

Run `ubci-list` to print this table from the CLI.

## Connection kwargs

Everything after the board name is forwarded to `BrainflowSource` → `BrainFlowInputParams`:

| Kwarg         | For                                        |
| ------------- | ------------------------------------------ |
| `serial_port` | USB/serial boards (`/dev/ttyUSB*`, `COM*`) |
| `mac_address` | Bluetooth boards                           |
| `ip_protocol` | WiFi protocol selector (board-specific)    |
| `ip_address`  | WiFi board IP                              |
| `ip_port`     | WiFi board port                            |
| `timeout`     | Board connection timeout (s)               |
| `preset`      | BrainFlow data preset (default EEG)        |
| `buffer_s`    | Ring-buffer depth (default 30 s)           |

The exact `ip_protocol`/`ip_port` values are board- and firmware-specific — check the BrainFlow board documentation.

## Which adapter to use

- **OpenBCI GUI already streaming?** Use the [LSL adapter](lsl.md) — no serial handling needed.
- **Headless/direct board access?** Use this adapter (or `BrainflowSource` with the raw `BoardIds` value).
- **Non-OpenBCI BrainFlow board?** Use the [BrainFlow adapter](brainflow.md) directly.

## Limits

- WiFi/Bluetooth params are pass-through and untested without hardware.
- `channel_names` are generic `ch0…chN` (BrainFlow doesn't expose labels); Cyton channel order is fixed by hardware docs.
- Daisy boards report combined channels; aux channels come through in `n_channels` depending on the BrainFlow preset.
