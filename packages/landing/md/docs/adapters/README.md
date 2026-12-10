---
title: 'Adapters overview'
description:
  'Acquisition adapters — stream live EEG from LSL, OpenBCI or any BrainFlow
  board into (channels, samples) windows for pipelines and BCI.'
order: 11
---

# Adapters

The `packages/adapters/` packages are the **acquisition layer** of Universal Brain Extensions: they turn live brain-signal streams into a common `(channels, samples)` float32 ring buffer that the pipeline, engine and future BCI decoder can consume. Buffering and the typed window format come from `universal-brain-contract` (`packages/contract`) — `StreamChunk` (data + timestamps + channel metadata + events) and `RingBuffer` — which engine and all three adapters share.

All three expose the same interface:

```python
src = SomeSource(...)   # see below
src.start()
print(src.sfreq, src.n_channels, src.channel_names)
print(src.channel_units)     # per-channel units or None when unknown
print(src.dropped_samples)   # samples lost to ring-buffer overflow
window = src.read(256)       # newest (channels, <=256) samples, or None on timeout
chunk = src.read_chunk(256)  # same window as a StreamChunk (timestamps, metadata, events)
src.stop()
# or: with SomeSource(...) as src: ...
```

`read(n)` returns the newest `n` samples per channel; the buffer holds the last ~30 s by default (`buffer_s`/`max_buffer_s` kwargs) via the shared `RingBuffer` — one eviction policy (time-based → sample-cap → chunk-count) and one `dropped` counter for every adapter.

## Install

Wheels for all three adapters ship on every [release](https://github.com/hieudoanm/universal.brain.extensions/releases/latest), along with `universal_brain_contract` — every adapter depends on it, so install its wheel first. Install the adapters you need — `openbci` builds on `brainflow`, so install both:

```bash
uv pip install \
  https://github.com/hieudoanm/universal.brain.extensions/releases/latest/download/universal_brain_contract-0.0.1-py3-none-any.whl \
  https://github.com/hieudoanm/universal.brain.extensions/releases/latest/download/universal_brain_adapter_brainflow-0.0.1-py3-none-any.whl \
  https://github.com/hieudoanm/universal.brain.extensions/releases/latest/download/universal_brain_adapter_openbci-0.0.1-py3-none-any.whl \
  https://github.com/hieudoanm/universal.brain.extensions/releases/latest/download/universal_brain_adapter_lsl-0.0.1-py3-none-any.whl
```

Or run from a clone: `cd packages/adapters/<name> && uv sync`.

## LSL — `universal-brain-adapter-lsl`

Works with **any** Lab Streaming Layer outlet: OpenBCI GUI, BrainFlow's LSL board, FieldTrip, Muse, Neuracle, playback of recorded streams, etc.

```python
from universal_brain_lsl import LslSource

# first EEG stream, or match by name
src = LslSource(stream_name="OpenBCI_GUI", stream_type="EEG")
src.start()
window = src.read(250)   # 1 s at 250 Hz
```

`pylsl.resolve_streams` does the discovery; `resolve_timeout` (default 5 s) controls how long `start()` waits for a matching stream.

## OpenBCI — `universal-brain-adapter-openbci`

Named presets over BrainFlow's OpenBCI board support — Cyton, Cyton+Daisy, Ganglion and WiFi variants:

```python
from universal_brain_openbci import OpenBCISource

# USB serial
src = OpenBCISource("cyton", serial_port="/dev/ttyUSB0")

# WiFi board — pass BrainFlow's ip_protocol/ip_address kwargs through
src = OpenBCISource("cyton_wifi", ip_protocol=1, ip_address="192.168.6.2")

# 8-channel Ganglion
src = OpenBCISource("ganglion", serial_port="/dev/ttyUSB1")
```

`ubci-list` prints the supported board names and BrainFlow board ids.

## BrainFlow — `universal-brain-adapter-brainflow`

The generic adapter for **any** BrainFlow-supported board (Muse, Emotiv, OpenBCI-derived research boards, …):

```python
from brainflow.board_shim import BoardIds
from universal_brain_brainflow import BrainflowSource

src = BrainflowSource(
    BoardIds.CYTON_BOARD,
    serial_port="/dev/ttyUSB0",
    preset=0,          # BrainFlow preset (0 = default EEG)
    buffer_s=30.0,
)
src.start()
```

## Typical use

Adapters produce raw windows; the usual next step is feeding them through the same functions the offline pipeline uses — e.g. bandpower features or Universal Brain embeddings — then a trained decoder:

```python
while True:
    window = src.read(int(src.sfreq))  # 1-second window
    if window is None:
        continue
    features = bandpower(window, src.sfreq)   # engine analytics function
    prediction = decoder.predict(features)    # your trained model
    emit(prediction)                          # LSL marker / OSC / stdout
```

## Limits

- **No hardware in tests** — suites fake the vendor SDKs; real serial/WiFi connections, board-specific params and disconnect handling are untested.
- `channel_names` are generic (`ch0…chN`) for BrainFlow boards — BrainFlow doesn't expose per-electrode labels. `channel_units` is likewise `[None, …]` there; LSL exposes the stream's declared units.
- If the consumer falls behind, the ring buffer drops the oldest samples — watch `dropped_samples` to detect gaps rather than silently decoding discontinuous data.
- These are acquisition only — decoding, actuation and experiment tracking are separate concerns (pipeline/engine today, a dedicated BCI package later).
