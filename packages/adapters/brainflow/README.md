# universal-brain-adapter-brainflow

`universal-brain-adapter-brainflow` (`universal_brain_brainflow`) is the **BrainFlow acquisition adapter** for [Universal Brain Extensions](https://github.com/hieudoanm/universal.brain.extensions) (UBX) — the open-source extension layer for Meta's Universal Brain Model.

It streams **any board supported by [BrainFlow](https://brainflow.org)** — OpenBCI, Muse, Emotiv, OpenBCI-derived research boards and dozens more — into an in-memory ring buffer of `(channels, samples)` float32 windows, which is the same data contract the UBX offline pipeline produces from files. Live windows can therefore feed the same downstream code: bandpower features, Universal Brain embeddings, trained decoders.

If your board is an OpenBCI board, prefer [`universal-brain-adapter-openbci`](../openbci/) — it adds named board presets (`"cyton"`, `"ganglion"`, …) on top of this class so you don't need to look up `BoardIds` values.

## Features

- **One class, every BrainFlow board** — `BrainflowSource(board_id, …)` wraps `brainflow.board_shim.BoardShim` behind a small, hardware-agnostic interface.
- **Non-blocking `read()`** — a background thread polls the board; `read()` waits up to `timeout` for enough samples and returns the newest window. `None` means "no data yet", never an exception.
- **Bounded memory** — the ring buffer holds at most `buffer_s` seconds (default 30 s) regardless of how long you stream.
- **Overflow accounting** — `dropped_samples` counts every sample discarded when the consumer falls behind, so gaps are detectable instead of silent.
- **Stream metadata** — `sfreq`, `n_channels`, `channel_names`, `channel_units` (BrainFlow doesn't expose units → `[None, …]`).

![BrainFlow adapter architecture](../../../assets/diagrams/png/03-adapter-brainflow.png)

- **Hardware-param passthrough** — serial, Bluetooth and IP connection parameters go straight to `BrainFlowInputParams`; no board-specific logic lives here.
- **Context-manager support** — `with BrainflowSource(...) as src:` guarantees `stop()` runs.

## Requirements

- Python ≥ 3.12
- `brainflow==5.24.0`, `numpy==2.5.5` (pinned in `pyproject.toml`)
- Board-specific drivers/firmware — that is BrainFlow's concern, not this package's. See <https://brainflow.org> for board setup.

## Install

### From the monorepo (development)

```bash
git clone https://github.com/hieudoanm/universal.brain.extensions
cd universal.brain.extensions/packages/adapters/brainflow
uv sync
```

### As a dependency of your own project

```toml
# pyproject.toml
dependencies = ["universal-brain-adapter-brainflow"]

[tool.uv.sources]
universal-brain-adapter-brainflow = { path = "/path/to/universal.brain.extensions/packages/adapters/brainflow" }
```

```bash
uv sync
```

## Quickstart

```python
from brainflow.board_shim import BoardIds
from universal_brain_brainflow import BrainflowSource

src = BrainflowSource(BoardIds.CYTON_BOARD, serial_port="/dev/ttyUSB0")
src.start()

print(src.sfreq)  # board sampling rate for the preset, e.g. 250.0
print(src.n_channels)  # rows reported for board+preset
print(src.channel_names)  # ['ch0', 'ch1', ...] — BrainFlow has no labels

window = src.read(256)  # newest (8, <=256) float32 window, or None
src.stop()
```

Context-manager form for a long-running loop:

```python
with BrainflowSource(BoardIds.MUSE_S_BOARD, ip_address="192.168.0.1") as src:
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

Note the orientation: BrainFlow's `get_board_data` returns `(samples, channels)` — the adapter transposes on push, so consumers always see `(channels, samples)` like MNE data and `.npy` embedding artefacts in the offline pipeline.

### `dropped_samples`

The buffer is capped at `buffer_s × sfreq` samples. If the pump produces faster than `read()` consumes, the oldest samples are discarded and counted:

```python
if src.dropped_samples:
    print(f"warning: {src.dropped_samples} samples dropped — consumer too slow")
```

Check it periodically in real-time loops; a non-zero, growing counter means your processing can't keep up (or `buffer_s` is too small for bursty reads).

## API reference

### `BrainflowSource(board_id, *, serial_port=None, mac_address=None,

ip_protocol=None, ip_address=None, ip_port=None, timeout=10.0, preset=0, poll_samples=32, buffer_s=30.0)`

| Argument       | Type    | Default | Meaning                                                             |
| -------------- | ------- | ------- | ------------------------------------------------------------------- |
| `board_id`     | `int`   | —       | `BoardIds.*` value (positional, required)                           |
| `serial_port`  | `str`   | `None`  | Serial device path — `/dev/ttyUSB0`, `/dev/ttyACM0`, `COM3`, …      |
| `mac_address`  | `str`   | `None`  | Bluetooth MAC address                                               |
| `ip_protocol`  | `int`   | `None`  | BrainFlow IP protocol selector (board-specific)                     |
| `ip_address`   | `str`   | `None`  | Network board IP                                                    |
| `ip_port`      | `str`   | `None`  | Network board port                                                  |
| `timeout`      | `float` | `10.0`  | Board connection timeout → `BrainFlowInputParams.timeout`           |
| `preset`       | `int`   | `0`     | BrainFlow data preset (`0` = `DEFAULT_PRESET`, EEG)                 |
| `poll_samples` | `int`   | `32`    | Samples requested per `get_board_data` poll — lower = lower latency |
| `buffer_s`     | `float` | `30.0`  | Ring-buffer depth in seconds                                        |

Only the parameters relevant to your connection type need to be set — the rest are ignored by BrainFlow.

### Methods

| Method                                    | Returns               | Behavior                                                                                                                                           |
| ----------------------------------------- | --------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------- |
| `start()`                                 | `None`                | `prepare_session` → read sfreq/channel count → `start_stream` → spawn pump thread. Raises on failure; releases the session if start is partial.    |
| `stop()`                                  | `None`                | Stops the pump thread, `stop_stream`, `release_session`. Safe after a failed `start()`.                                                            |
| `read(n_samples=None, timeout=1.0)`       | `np.ndarray \| None`  | Newest `(channels, ≤n)` float32 window; `None` if nothing arrived within `timeout` or after `stop()`.                                              |
| `read_chunk(n_samples=None, timeout=1.0)` | `StreamChunk \| None` | Same window as a `universal_brain_contract.StreamChunk` — channel metadata + board/preset provenance; `timestamps` is `None` (BrainFlow has none). |
| `__enter__` / `__exit__`                  | `Self` / `None`       | Context manager — `start()` on enter, `stop()` on exit.                                                                                            |

### Properties (valid after `start()`)

| Property          | Type                 | Meaning                                                                                                                |
| ----------------- | -------------------- | ---------------------------------------------------------------------------------------------------------------------- |
| `sfreq`           | `float`              | Board sampling rate for the active preset                                                                              |
| `n_channels`      | `int`                | Rows reported by `BoardShim.get_num_rows`                                                                              |
| `channel_names`   | `list[str]`          | `['ch0', 'ch1', …]` — generic; BrainFlow has no labels                                                                 |
| `channel_units`   | `list[str \| None]`  | `[None, …]` — BrainFlow doesn't expose units                                                                           |
| `channel_types`   | `list[str]`          | `["", …]` — BrainFlow doesn't identify channel types                                                                   |
| `dropped_samples` | `int`                | Cumulative samples discarded by buffer overflow                                                                        |
| `buffer`          | `RingBuffer \| None` | The underlying `universal_brain_contract.RingBuffer` (`None` before `start()`) — exposes `size`, `dropped`, `newest()` |
| `state`           | `str`                | `idle` → `running` → `stopped`, or `error` if the pump died                                                            |
| `last_error`      | `Exception \| None`  | The exception that ended the pump thread, if any                                                                       |
| `board_id`        | `int`                | The `BoardIds` value passed at construction                                                                            |
| `preset`          | `int`                | The data preset in use                                                                                                 |

## How it works

```
BoardShim.prepare_session()
  → get_board_sampling_rate(preset)   # e.g. 250.0 Hz
  → BoardShim.get_num_rows(board_id)  # e.g. 8
  → BoardShim.start_stream()
  → daemon thread "brainflow-source":
       get_board_data(poll_samples, preset)   # POP semantics — samples
       → transpose → append to ring buffer    # are consumed, not peeked
       → evict oldest while size > buffer_s × sfreq (counted in dropped_samples)
read(n): wait ≤ timeout for _size ≥ n → return newest (channels, n) slice
stop():   thread join → stop_stream → release_session
```

Two details worth knowing:

- **`get_board_data` pops.** BrainFlow keeps its own ring buffer; this call removes samples. That is what we want (no duplicates), but it also means the adapter buffer is the _only_ copy — don't expect to re-read history beyond `buffer_s`.
- **Errors end the pump, not the process.** If the shim raises inside the pump thread (cable unplugged, board reset), the thread exits quietly and `read()` starts timing out. There is no auto-reconnect — call `stop()` then `start()` on a fresh `BrainflowSource` (or the same one) to recover.

## Finding your board id

`board_id` is any `brainflow.board_shim.BoardIds` member:

```python
from brainflow.board_shim import BoardIds

# Common ones
BoardIds.CYTON_BOARD  # 0  — OpenBCI Cyton (8/16/32 ch)
BoardIds.GANGLION_BOARD  # 1  — OpenBCI Ganglion (4/8 ch)
BoardIds.CYTON_DAISY_BOARD  # 2  — Cyton + Daisy
BoardIds.GANGLION_WIFI_BOARD  # 4
BoardIds.CYTON_WIFI_BOARD  # 5
BoardIds.MUSE_S_BOARD  # …
BoardIds.EMOTIBIT_BOARD  # …
BoardIds.EXPLORE_8_CHAN_BOARD  # …

# Or list everything:
print([b for b in dir(BoardIds) if b.endswith("_BOARD")])
```

Sampling rate and channel count depend on **both** the board and `preset` (EEG vs EMG vs other montages) — always read `src.sfreq`/`src.n_channels` after `start()` rather than hardcoding.

## Integration examples

### 1. One-second windows → bandpower features

```python
import numpy as np
from brainflow.board_shim import BoardIds
from universal_brain_brainflow import BrainflowSource

with BrainflowSource(BoardIds.CYTON_BOARD, serial_port="/dev/ttyUSB0") as src:
    win = int(src.sfreq)  # 1 second
    while True:
        w = src.read(win, timeout=1.0)
        if w is None:
            continue
        # w: (channels, win) float32 — same layout as offline .npy data
        features = bandpower(w, src.sfreq)  # engine analytics function
        emit(features)
```

### 2. Replay/simulate without hardware

The test suite fakes `BoardShim` — the same trick replays synthetic data through the real code path:

```python
import numpy as np
from unittest.mock import patch
from universal_brain_brainflow import source as mod


class FakeShim:  # see tests/test_source.py for a complete version
    ...


with patch.object(mod, "BoardShim", FakeShim):
    src = BrainflowSource(0)
    src.start()
    window = src.read(64)
```

### 3. Multi-window accumulation for UB embeddings

UB processors expect fixed-length windows (~seconds). Accumulate `read()` output until you have enough samples:

```python
need = int(src.sfreq * 4.0)  # 4-second window
buf = np.empty((src.n_channels, 0), dtype=np.float32)
while buf.shape[1] < need:
    w = src.read(need - buf.shape[1], timeout=1.0)
    if w is not None:
        buf = np.concatenate([buf, w], axis=1)
# buf[:, -need:] is your UB-ready window
```

## Platform notes

- **Linux** — serial ports appear as `/dev/ttyUSB*` or `/dev/ttyACM*`; check `dmesg`/`lsusb` if the board isn't found. User may need the `dialout` group.
- **macOS** — serial boards often need a driver (e.g. FTDI VCP); WiFi boards just need the right `ip_protocol`/`ip_address`.
- **Windows** — COM ports (`COM3`); run BrainFlow's board setup docs first.
- **WiFi boards** — broadcast discovery vs. known-IP connection differ per board; the `ip_*` kwargs are passed through verbatim, so check BrainFlow's board documentation for the correct `ip_protocol` value.

## Testing

```bash
cd packages/adapters/brainflow
uv run pytest          # BoardShim is faked — no hardware needed
uv run ruff check .
```

Tests cover metadata after `start()`, window shape/dtype, timeout behavior, connection-param forwarding, `dropped_samples` accounting and `channel_units`. Coverage ≥ 80% is enforced (`--cov-fail-under=80` in `scripts/check.sh`).

## Limits and known gaps

- **No real-hardware tests** — serial paths, WiFi params, board presets and disconnect recovery are unverified against physical devices.
- `channel_names` are generic `ch0…chN` — BrainFlow doesn't expose electrode labels; channel order comes from board documentation.
- `channel_units` is `[None, …]` — BrainFlow doesn't report physical units, so downstream code must assume device-appropriate scaling (typically µV).
- **No timestamps** — `read()` returns samples only; wall-clock alignment must be reconstructed from `sfreq` and read timing.
- **No auto-reconnect** — pump-thread errors end acquisition silently (detect via `dropped_samples`/`read()` timeouts); restart manually.
- **No event/marker channel** — stimulus markers are not extracted; boards that support them expose them through BrainFlow's aux channels.

## Links

- Repo: <https://github.com/hieudoanm/universal.brain.extensions>
- Docs site (adapter guides): `/docs/adapters/brainflow/` on the project site
- BrainFlow: <https://brainflow.org> · `pip install brainflow` source:
  <https://github.com/brainflow-dev/brainflow>
- Sibling adapters: [`universal-brain-adapter-lsl`](../lsl/), [`universal-brain-adapter-openbci`](../openbci/)
