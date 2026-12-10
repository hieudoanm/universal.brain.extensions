# universal-brain-adapter-lsl

`universal-brain-adapter-lsl` (`universal_brain_lsl`) is the **Lab Streaming Layer acquisition adapter** for [Universal Brain Extensions](https://github.com/hieudoanm/universal.brain.extensions) (UBX) — the open-source extension layer for Meta's Universal Brain Model.

It resolves **any [LSL](https://github.com/sccn/labstreaminglayer) stream** on the local network — EEG, but also EMG, motion, markers, or anything else numeric — and buffers incoming chunks into `(channels, samples)` float32 windows, the same data contract the UBX offline pipeline produces from files. Because LSL is the lingua franca of neurotech software, this one adapter covers OpenBCI GUI, BrainFlow's LSL board, FieldTrip, LabRecorder playback, Muse, and anything else that speaks LSL.

## Features

- **Vendor-agnostic** — connects to whatever LSL outlet is broadcasting; no board drivers, no serial ports, no firmware.
- **Real channel metadata** — LSL streams carry channel labels _and_ physical units in their stream info; `channel_names` and `channel_units` expose both (unlike the BrainFlow adapter, which has neither).
- **Non-blocking `read()`** — a background thread pulls chunks; `read()` waits up to `timeout` for enough samples and returns the newest window. `None` means "no data yet", never an exception.
- **Bounded memory** — the ring buffer holds at most `max_buffer_s` seconds (default 30 s) regardless of how long you stream.
- **Overflow accounting** — `dropped_samples` counts every sample discarded when the consumer falls behind, so gaps are detectable instead of silent.
- **Context-manager support** — `with LslSource(...) as src:` guarantees `stop()` runs.

![LSL adapter architecture](../../../assets/diagrams/png/04-adapter-lsl.png)

## Requirements

- Python ≥ 3.12
- `pylsl==1.20.1`, `numpy==2.5.5` (pinned in `pyproject.toml`)
- A running **LSL outlet** — the adapter is only the consumer side
- `liblsl` shared library — `pylsl` wheels bundle it on most platforms; on macOS `brew install liblsl` if resolution fails.

## Install

### From the monorepo (development)

```bash
git clone https://github.com/hieudoanm/universal.brain.extensions
cd universal.brain.extensions/packages/adapters/lsl
uv sync
```

### As a dependency of your own project

```toml
# pyproject.toml
dependencies = ["universal-brain-adapter-lsl"]

[tool.uv.sources]
universal-brain-adapter-lsl = { path = "/path/to/universal.brain.extensions/packages/adapters/lsl" }
```

```bash
uv sync
```

## Quickstart

```python
from universal_brain_lsl import LslSource

src = LslSource(stream_name="OpenBCI_GUI", stream_type="EEG")
src.start()

print(src.sfreq)  # nominal sampling rate, e.g. 250.0
print(src.n_channels)  # number of channels on the resolved stream
print(src.channel_names)  # LSL channel labels, e.g. ['Fp1', 'Fp2', ...]
print(src.channel_units)  # declared units, e.g. ['microvolts', ...]

window = src.read(250)  # newest (channels, <=250) float32 window, or None
src.stop()
```

Context-manager form for a long-running loop:

```python
with LslSource(stream_type="EEG") as src:
    while True:
        window = src.read(int(src.sfreq), timeout=0.5)
        if window is None:
            continue
        process(window)
```

## The data contract

Everything this package produces follows one layout:

| Property        | Value                                                          |
| --------------- | -------------------------------------------------------------- |
| Array shape     | `(channels, samples)` — **channels first**                     |
| Dtype           | `float32`                                                      |
| Window contents | The **newest** samples; older samples are evicted first        |
| `read(n)`       | Up to `n` newest samples per channel (fewer only on timeout)   |
| `read()`        | The entire buffered window                                     |
| Timeout         | `read()` returns `None` if the buffer is empty when it expires |
| Empty buffer    | `None`, never an empty array or an exception                   |

Note the orientation: pylsl's `pull_chunk` returns `(samples, channels)` float64 — the adapter transposes and casts to float32 on push, so consumers always see `(channels, samples)` like MNE data and `.npy` embedding artefacts in the offline pipeline.

### `dropped_samples`

The buffer is capped at `max_buffer_s × sfreq` samples. If the stream produces faster than `read()` consumes, the oldest samples are discarded and counted:

```python
if src.dropped_samples:
    print(f"warning: {src.dropped_samples} samples dropped — consumer too slow")
```

Check it periodically in real-time loops; a non-zero, growing counter means your processing can't keep up (or `max_buffer_s` is too small for bursty reads).

## API reference

### `LslSource(stream_name=None, stream_type="EEG", *, max_buffer_s=30.0,

max_chunk=1024, resolve_timeout=5.0)`

| Argument          | Type    | Default | Meaning                                                            |
| ----------------- | ------- | ------- | ------------------------------------------------------------------ |
| `stream_name`     | `str`   | `None`  | Substring match on the LSL stream name (case-insensitive contains) |
| `stream_type`     | `str`   | `"EEG"` | LSL stream type to resolve (`"EEG"`, `"EMG"`, `"Markers"`, …)      |
| `max_buffer_s`    | `float` | `30.0`  | Seconds of data kept in the ring buffer                            |
| `max_chunk`       | `int`   | `1024`  | Max samples pulled per `pull_chunk` call                           |
| `resolve_timeout` | `float` | `5.0`   | Seconds `start()` waits for a matching stream before raising       |

### Methods

| Method                                    | Returns               | Behavior                                                                                                                                       |
| ----------------------------------------- | --------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------- |
| `start()`                                 | `None`                | Resolves the stream, opens the inlet, spawns the pull thread. Raises `RuntimeError` if nothing matches.                                        |
| `stop()`                                  | `None`                | Stops the pull thread and closes the LSL inlet. Safe to call after a failed `start()`.                                                         |
| `read(n_samples=None, timeout=1.0)`       | `np.ndarray \| None`  | Newest `(channels, ≤n)` float32 window; `None` if nothing arrived within `timeout` or after `stop()`.                                          |
| `read_chunk(n_samples=None, timeout=1.0)` | `StreamChunk \| None` | Same window as a `universal_brain_contract.StreamChunk` — per-sample LSL timestamps, channel names/types/units, stream identity in `metadata`. |
| `__enter__` / `__exit__`                  | `Self` / `None`       | Context manager — `start()` on enter, `stop()` on exit.                                                                                        |

### Properties (valid after `start()`)

| Property          | Type                 | Meaning                                                                                                                |
| ----------------- | -------------------- | ---------------------------------------------------------------------------------------------------------------------- |
| `sfreq`           | `float`              | `nominal_srate`, or estimated from chunk timestamps when the stream reports `0` (irregular rate)                       |
| `n_channels`      | `int`                | Number of channels declared by the stream                                                                              |
| `channel_names`   | `list[str]`          | Channel labels; falls back to `ch0…chN` for unlabeled channels                                                         |
| `channel_types`   | `list[str]`          | LSL channel types lowercased (`"eeg"`, `"eog"`, …; `""` if unset)                                                      |
| `channel_units`   | `list[str \| None]`  | Declared physical units per channel (`None` if unset)                                                                  |
| `dropped_samples` | `int`                | Cumulative samples discarded by buffer overflow                                                                        |
| `buffer`          | `RingBuffer \| None` | The underlying `universal_brain_contract.RingBuffer` (`None` before `start()`) — exposes `size`, `dropped`, `newest()` |
| `state`           | `str`                | `idle` → `running` → `stopped`, or `error` if the pump died                                                            |
| `last_error`      | `Exception \| None`  | The exception that ended the pump thread, if any                                                                       |

## Stream discovery

`start()` calls `pylsl.resolve_streams(name=..., type=...)` and connects to the **first** match. To see what's broadcasting before you connect:

```python
import pylsl

for info in pylsl.resolve_streams():  # all streams, any type
    print(
        info.name(),  # stream name
        "|",
        info.type(),  # stream type ('EEG', 'Markers', ...)
        "|",
        info.nominal_srate(),
        "Hz",
        "|",
        len(info.channel_format()),
        "channels",
    )

# or filter the way LslSource does:
infos = pylsl.resolve_streams(name="OpenBCI", type="EEG", timeout=5.0)
```

If several EEG streams exist on the network, pass `stream_name` — resolution is first-match, not user-selected. `stream_type=""` (or a non-EEG type) works for markers, EMG, or any other numeric stream.

## How it works

```
pylsl.resolve_streams(name, type, resolve_timeout)
  → pylsl.StreamInlet(info, max_buflen=max_buffer_s, as_numpy=True)
  → inlet.open_stream()
  → daemon thread "lsl-source":
       inlet.pull_chunk(timeout=0.2, max_samples=max_chunk)
         returns (samples, channels) float64
       → transpose → float32 → append to ring buffer
       → evict oldest while size > max_buffer_s × sfreq
         (counted in dropped_samples)
read(n): wait ≤ timeout for _size ≥ n → return newest (channels, n) slice
stop():   thread join → inlet.close_stream()
```

Two details worth knowing:

- **`pull_chunk` returns `(samples, channels)`**, not `(channels, samples)` — the adapter transposes on push so consumers always see the UBX layout.
- **Errors end the pump, not the process.** If the inlet raises inside the pump thread (outlet stopped, network glitch), the thread exits quietly and `read()` starts timing out. There is no auto-reconnect — call `stop()` then `start()` again to re-resolve and reconnect.

## What can stream into it

| Source                     | How                                                            |
| -------------------------- | -------------------------------------------------------------- |
| **OpenBCI GUI**            | Its LSL output — proper channel labels, µV units               |
| **BrainFlow LSL board**    | `BrainFlowBoardShim` LSL mode — same consumer, any BF board    |
| **FieldTrip / MATLAB**     | FieldTrip's LSL outlet                                         |
| **LabRecorder / `lslsys`** | Replay recorded `.xdf` files for offline-through-adapter tests |
| **Muse / Emotiv apps**     | Any app that publishes an LSL EEG stream                       |
| **Custom outlets**         | `pylsl.StreamOutlet` / `liblsl` in any language                |

## Integration examples

### 1. One-second windows → bandpower features

```python
with LslSource(stream_type="EEG") as src:
    win = int(src.sfreq)  # 1 second
    while True:
        w = src.read(win, timeout=1.0)
        if w is None:
            continue
        # w: (channels, win) float32 — same layout as offline .npy data
        features = bandpower(w, src.sfreq)  # engine analytics function
        emit(features)
```

### 2. Consume a marker stream alongside EEG

LSL markers are just another stream type — open a second source:

```python
eeg = LslSource(stream_type="EEG")
markers = LslSource(stream_name="Markers", stream_type="Markers")
eeg.start()
markers.start()
# markers.read() returns trigger codes as (channels, samples) float32
```

### 3. Replay a recording for testing

Record an LSL session with LabRecorder, then replay the `.xdf` through `lslsys` — `LslSource` can't tell the difference from live hardware.

## Platform notes

- **All desktop OSes** — `pylsl` wheels bundle `liblsl` on Windows, macOS and Linux. If import fails on macOS, `brew install liblsl`.
- **Networking** — LSL uses UDP multicast; corporate/VPN networks that filter multicast will break discovery. Wired setups may need `pylsl.resolve_streams` to run on the same host as the outlet.
- **Container/CI** — there is no real stream in tests; the suite fakes `pylsl`, so nothing here requires network access.

## Testing

```bash
cd packages/adapters/lsl
uv run pytest          # pylsl is faked — no LSL stream needed
uv run ruff check .
```

Tests cover stream resolution + metadata, window shape/dtype, inlet lifecycle, `channel_units`, and `dropped_samples` accounting. Coverage ≥ 80% is enforced (`--cov-fail-under=80` in `scripts/check.sh`).

## Limits and known gaps

- **First-match resolution** — with multiple same-type streams you must disambiguate via `stream_name`; there is no picker UI.
- **Channel labels depend on the outlet** — some sources send `ch1`, `ch2`, … or empty labels (the adapter falls back to `ch0…chN`).
- **`sfreq` is nominal** — LSL streams can be irregular; `read()` returns samples, not timestamps, so true sample timing isn't recoverable here.
- **No timestamps** — same as every adapter: wall-clock alignment must be reconstructed from `sfreq` and read timing.
- **No auto-reconnect** — pump-thread errors end acquisition silently (detect via `dropped_samples`/`read()` timeouts); restart manually.
- **No chunk timestamps exposed** — `pull_chunk`'s second return value (per-sample LSL timestamps) is currently discarded; only the signal matrix is kept.

## Links

- Repo: <https://github.com/hieudoanm/universal.brain.extensions>
- Docs site (adapter guides): `/docs/adapters/lsl/` on the project site
- LSL: <https://github.com/sccn/labstreaminglayer> · pylsl:
  <https://github.com/pypi/pylsl>
- Sibling adapters: [`universal-brain-adapter-brainflow`](../brainflow/), [`universal-brain-adapter-openbci`](../openbci/)
