# universal-brain-adapter-lsl

Lab Streaming Layer acquisition adapter for Universal Brain Extensions —
resolves any [LSL](https://github.com/sccn/labstreaminglayer) stream (EEG,
here optimized for brain signals but works for any numeric stream) and
buffers it into `(channels, samples)` float32 windows.

## Install

This is a `uv` project. From a clone of the monorepo:

```bash
cd packages/adapters/lsl
uv sync
```

Or as a dependency of your own project:

```toml
# pyproject.toml
dependencies = ["universal-brain-adapter-lsl"]

[tool.uv.sources]
universal-brain-adapter-lsl = { path = "../universal.brain.extensions/packages/adapters/lsl" }
```

Requires Python ≥ 3.12 and `pylsl` (pure-Python bindings over the LSL shared
library — on macOS `brew install liblsl` if the wheel can't find it).

## Usage

```python
from universal_brain_lsl import LslSource

src = LslSource(stream_name="OpenBCI_GUI", stream_type="EEG")
src.start()

print(src.sfreq)  # nominal sampling rate, e.g. 250.0
print(src.n_channels)  # number of channels on the resolved stream
print(src.channel_names)  # LSL channel labels, e.g. ['Fp1', 'Fp2', ...]

window = src.read(250)  # newest (channels, <=250) samples, float32
src.stop()
```

Context-manager form for a processing loop:

```python
with LslSource(stream_type="EEG") as src:
    while True:
        window = src.read(int(src.sfreq), timeout=0.5)
        if window is not None:
            process(window)
```

## API

### `LslSource(stream_name=None, stream_type="EEG", *, max_buffer_s=30.0,

max_chunk=1024, resolve_timeout=5.0)`

| Argument          | Default | Meaning                                       |
| ----------------- | ------- | --------------------------------------------- |
| `stream_name`     | `None`  | Substring match on the LSL stream name        |
| `stream_type`     | `"EEG"` | LSL stream type to resolve                    |
| `max_buffer_s`    | `30.0`  | Seconds of data kept in the ring buffer       |
| `max_chunk`       | `1024`  | Max samples pulled per `pull_chunk` call      |
| `resolve_timeout` | `5.0`   | Seconds `start()` waits for a matching stream |

### Methods / properties

- `start()` — resolves the stream, opens the inlet, spawns the pull thread.
  Raises `RuntimeError` if no stream matches within `resolve_timeout`.
- `stop()` — stops the thread and closes the inlet.
- `read(n_samples=None, timeout=1.0)` — newest `(channels, n)` window as
  float32, or `None` on timeout/stop.
- `sfreq`, `n_channels`, `channel_names`, `channel_units` — from the resolved
  `StreamInfo`, valid after `start()`. `dropped_samples` counts samples lost
  to ring-buffer overflow.
- Context manager (`with`).

## Stream discovery

`start()` calls `pylsl.resolve_streams(name=..., type=...)` and connects to
the **first** match. To see what's on the network:

```python
import pylsl

for info in pylsl.resolve_streams():
    print(info.name(), info.type(), info.nominal_srate(), len(info.channel_format()))
```

If several EEG streams exist, pass `stream_name` — resolution is
first-match, not user-selected.

## How it works

`pull_chunk(timeout=0.2, max_samples=max_chunk)` runs on a daemon thread;
each chunk arrives as `(samples, channels)` float64 and is transposed to
`(channels, samples)` float32 in the ring buffer (capped at
`max_buffer_s × sfreq` samples). `read()` waits up to `timeout` for enough
samples, then returns the newest window.

## Typical pairing

- **OpenBCI GUI** — its LSL output streams EEG with proper channel labels.
- **BrainFlow LSL board** — same consumer regardless of acquisition hardware.
- **Playback** — `lslsys`/`LabRecorder` can replay recorded `.xdf` streams
  for offline-through-the-adapter testing.
- **FieldTrip / Neuracle / Muse** — anything with an LSL outlet.

## Testing

```bash
uv run pytest          # 3 tests, pylsl faked — no LSL stream needed
uv run ruff check .
```

Coverage ≥ 80% enforced (`--cov-fail-under=80` in `check.sh`).

## Limits

- Channel labels come from the LSL outlet — quality depends on the source
  (some outlets send `ch1`, `ch2`, …).
- No hardware/network tests in CI; resolution and pull logic are faked.
- The pump thread breaks on inlet errors — restart `start()` after a
  stream dropout.
