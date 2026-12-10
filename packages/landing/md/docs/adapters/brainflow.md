---
title: 'BrainFlow adapter'
description:
  'universal-brain-adapter-brainflow — stream any BrainFlow-supported board into
  (channels, samples) windows.'
order: 14
---

# BrainFlow adapter

`universal-brain-adapter-brainflow` (`packages/adapters/brainflow`, module `universal_brain_brainflow`) is the generic acquisition adapter: it streams **any** [BrainFlow](https://brainflow.org)-supported board — OpenBCI, Muse, Emotiv, Interaxon, OpenBCI-derived research boards and more — into a ring buffer of `(channels, samples)` float32 windows.

For OpenBCI boards specifically, prefer [`universal-brain-adapter-openbci`](openbci.md), which adds board-name presets on top of this class.

## Install

```bash
uv pip install \
  https://github.com/hieudoanm/universal.brain.extensions/releases/latest/download/universal_brain_contract-0.0.1-py3-none-any.whl \
  https://github.com/hieudoanm/universal.brain.extensions/releases/latest/download/universal_brain_adapter_brainflow-0.0.1-py3-none-any.whl
```

The wheel pulls in `brainflow` + `numpy`. Board support, firmware and drivers are BrainFlow's responsibility — see <https://brainflow.org>.

## Usage

```python
from brainflow.board_shim import BoardIds
from universal_brain_brainflow import BrainflowSource

src = BrainflowSource(
    BoardIds.CYTON_BOARD,          # any BoardIds.* value
    serial_port="/dev/ttyUSB0",    # connection params — see table below
)
src.start()

print(src.sfreq)          # board sampling rate for the preset
print(src.n_channels)     # rows reported for the preset
print(src.channel_names)  # ['ch0', 'ch1', ...] — BrainFlow has no labels

window = src.read(256)    # newest (channels, <=256) samples
src.stop()
```

Context-manager form:

```python
with BrainflowSource(BoardIds.MUSE_S_BOARD, ip_address="192.168.0.1") as src:
    while True:
        window = src.read(int(src.sfreq), timeout=0.5)
        if window is not None:
            process(window)
```

## Constructor arguments

| Argument       | Default | Meaning                                             |
| -------------- | ------- | --------------------------------------------------- |
| `board_id`     | —       | `BoardIds.*` value (positional, required)           |
| `serial_port`  | `None`  | Serial device path (`/dev/ttyUSB0`, `COM3`, …)      |
| `mac_address`  | `None`  | Bluetooth MAC                                       |
| `ip_protocol`  | `None`  | BrainFlow IP protocol selector                      |
| `ip_address`   | `None`  | Network board IP                                    |
| `ip_port`      | `None`  | Network board port                                  |
| `timeout`      | `10.0`  | Connection timeout passed to `BrainFlowInputParams` |
| `preset`       | `0`     | BrainFlow data preset (`DEFAULT_PRESET` = EEG)      |
| `poll_samples` | `32`    | Samples requested per `get_board_data` poll         |
| `buffer_s`     | `30.0`  | Ring-buffer depth in seconds                        |

`read(n_samples=None, timeout=1.0)` semantics are identical to the other adapters — see [Adapters overview](README.md).
`read_chunk(n_samples=None, timeout=1.0)` returns the newest window as a
`StreamChunk` (timestamps, channel names/types/units, stream identity).
For inference use `consumer()` → `StreamConsumer.read_new(...)`: incremental
per-consumer reads where each sample is delivered exactly once and buffer
eviction is reported via `dropped_samples`/`contiguous` — see
[Streaming reliability](../concepts/streaming.md). `dropped_samples` and
`state`/`last_error` expose loss and pump health.

## How it works internally

`start()` calls `BoardShim.prepare_session()` → reads sampling rate and channel count → `start_stream()`, then a daemon thread polls `BoardShim.get_board_data(n, preset)` — which **pops** samples out of BrainFlow's ring buffer — into the adapter's own `(channels, samples)` buffer. `stop()` stops the stream and releases the session; the session is also released if `start()` fails partway.

## Board ids

`board_id` is any `brainflow.board_shim.BoardIds` member, e.g. `CYTON_BOARD` (0), `GANGLION_BOARD` (1), `MUSE_S_BOARD`, `EMOTIBIT_BOARD`, `EXPLORE_8_CHAN_BOARD`. List them:

```python
from brainflow.board_shim import BoardIds
print([b for b in dir(BoardIds) if b.endswith("_BOARD")])
```

Channel count/sampling rate depend on the board **and** `preset` (`BoardShim.get_num_rows` / `get_board_sampling_rate`).

## Typical pairing

- **Direct hardware access** in scripts/notebooks — the usual case.
- **The future BCI loop** — `read()` windows feed preprocess → embed → decode directly, no file round-trip.
- **Testing without hardware** — `tests/` fakes `BoardShim`; you can do the same to replay synthetic data through the same code path.

## Limits

- No real-hardware tests — serial paths, WiFi params, board presets and disconnect recovery are unverified against physical devices.
- `channel_names` are generic `ch0…chN`; BrainFlow doesn't expose electrode labels, so channel-order knowledge comes from board docs.
- `poll_samples` trades latency vs throughput — lower for real-time, higher for batch-ish reads.
