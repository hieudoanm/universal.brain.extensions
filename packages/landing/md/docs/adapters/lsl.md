---
title: 'LSL adapter'
description:
  'universal-brain-adapter-lsl — resolve any Lab Streaming Layer stream into
  (channels, samples) windows.'
order: 12
---

# LSL adapter

`universal-brain-adapter-lsl` (`packages/adapters/lsl`, module `universal_brain_lsl`) resolves a [Lab Streaming Layer](https://github.com/sccn/labstreaminglayer) stream and buffers it for windowed reads. It is the most generic adapter — anything that speaks LSL works: OpenBCI GUI, BrainFlow's LSL output, FieldTrip, Neuracle, Muse, or a recorded stream played back.

## Install

```bash
uv pip install \
  https://github.com/hieudoanm/universal.brain.extensions/releases/latest/download/universal_brain_contract-0.0.1-py3-none-any.whl \
  https://github.com/hieudoanm/universal.brain.extensions/releases/latest/download/universal_brain_adapter_lsl-0.0.1-py3-none-any.whl
```

Then `uv sync`/use it in your project. Requires `pylsl` (pure-Python bindings over the LSL shared library — on macOS `brew install liblsl` if the wheel can't find it).

## Usage

```python
from universal_brain_lsl import LslSource

src = LslSource(stream_name="OpenBCI_GUI", stream_type="EEG")
src.start()

print(src.sfreq)          # nominal sampling rate, e.g. 250.0
print(src.n_channels)     # number of channels on the resolved stream
print(src.channel_names)  # LSL channel labels, e.g. ['Fp1', 'Fp2', ...]

window = src.read(250)    # newest (channels, <=250) samples
src.stop()
```

Or as a context manager:

```python
with LslSource(stream_type="EEG") as src:
    while True:
        window = src.read(int(src.sfreq), timeout=0.5)
        if window is not None:
            process(window)
```

## Constructor arguments

| Argument          | Default | Meaning                                       |
| ----------------- | ------- | --------------------------------------------- |
| `stream_name`     | `None`  | Substring match on the LSL stream name        |
| `stream_type`     | `"EEG"` | LSL stream type to resolve                    |
| `max_buffer_s`    | `30.0`  | Seconds of data kept in the ring buffer       |
| `max_chunk`       | `1024`  | Max samples pulled per `pull_chunk` call      |
| `resolve_timeout` | `5.0`   | Seconds `start()` waits for a matching stream |

`read(n_samples=None, timeout=1.0)` returns the newest `n_samples` columns per channel as float32, or `None` if the buffer stays below `n_samples` for `timeout` seconds (or the source was stopped).

`read_chunk(n_samples=None, timeout=1.0)` returns the newest window as a
`StreamChunk` (timestamps, channel names/types/units, stream identity).
For inference use `consumer()` → `StreamConsumer.read_new(...)`: incremental
per-consumer reads where each sample is delivered exactly once and buffer
eviction is reported via `dropped_samples`/`contiguous` — see
[Streaming reliability](../concepts/streaming.md). `dropped_samples` and
`state`/`last_error` expose loss and pump health.

## Stream discovery

`start()` calls `pylsl.resolve_streams(name=..., type=...)` and connects to the **first** match. To see what's on the network:

```python
import pylsl
for info in pylsl.resolve_streams():
    print(info.name(), info.type(), info.nominal_srate(),
          len(info.channel_format()))
```

If several EEG streams exist, pass `stream_name` to pick the right one — resolution is first-match, not user-selected.

## Typical pairing

- **OpenBCI GUI** — its "LSL" output streams EEG with proper channel labels.
- **BrainFlow** — `BrainflowSource` boards can stream to LSL via the GUI or `lsl` board type; useful when you want the same consumer regardless of acquisition hardware.
- **Playback** — tools like `lslsys`/`LabRecorder` can replay recorded `.xdf` streams for offline-through-the-adapter testing.

## Limits

- Channel labels come from the LSL outlet — quality depends on the source (some outlets send `ch1`, `ch2`, …).
- No hardware tests in CI; resolution/pull logic is faked in `tests/`.
- The pump thread breaks on inlet errors — check `src._running`/restart `start()` after a stream dropout.
