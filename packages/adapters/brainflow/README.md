# universal-brain-adapter-brainflow

BrainFlow acquisition adapter for Universal Brain Extensions — streams any
[BrainFlow](https://brainflow.org)-supported board (OpenBCI, Muse, Emotiv,
OpenBCI-derived research boards, …) into an in-memory ring buffer of
`(channels, samples)` float32 windows.

For OpenBCI boards specifically, use
`universal-brain-adapter-openbci` (`packages/adapters/openbci`), which adds
board-name presets on top of this class.

## Install

This is a `uv` project. From a clone of the monorepo:

```bash
cd packages/adapters/brainflow
uv sync
```

Or as a dependency of your own project:

```toml
# pyproject.toml
dependencies = ["universal-brain-adapter-brainflow"]

[tool.uv.sources]
universal-brain-adapter-brainflow = { path = "../universal.brain.extensions/packages/adapters/brainflow" }
```

Requires Python ≥ 3.12 and the `brainflow` wheel (board firmware/drivers are
BrainFlow's concern — see <https://brainflow.org>).

## Usage

```python
from brainflow.board_shim import BoardIds
from universal_brain_brainflow import BrainflowSource

src = BrainflowSource(
    BoardIds.CYTON_BOARD,  # any BoardIds.* value
    serial_port="/dev/ttyUSB0",  # connection params — see below
)
src.start()

print(src.sfreq)  # board sampling rate for the preset
print(src.n_channels)  # rows reported for the preset
print(src.channel_names)  # ['ch0', 'ch1', ...] — BrainFlow has no labels

window = src.read(256)  # newest (channels, <=256) samples, float32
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

## API

### `BrainflowSource(board_id, *, serial_port=None, mac_address=None,

ip_protocol=None, ip_address=None, ip_port=None, timeout=10.0, preset=0,
poll_samples=32, buffer_s=30.0)`

| Argument       | Default | Meaning                                                   |
| -------------- | ------- | --------------------------------------------------------- |
| `board_id`     | —       | `BoardIds.*` value (positional, required)                 |
| `serial_port`  | `None`  | Serial device path (`/dev/ttyUSB0`, `COM3`, …)            |
| `mac_address`  | `None`  | Bluetooth MAC                                             |
| `ip_protocol`  | `None`  | BrainFlow IP protocol selector                            |
| `ip_address`   | `None`  | Network board IP                                          |
| `ip_port`      | `None`  | Network board port                                        |
| `timeout`      | `10.0`  | Connection timeout → `BrainFlowInputParams.timeout`       |
| `preset`       | `0`     | BrainFlow data preset (`DEFAULT_PRESET` = EEG)            |
| `poll_samples` | `32`    | Samples per `get_board_data` poll — lower = lower latency |
| `buffer_s`     | `30.0`  | Ring-buffer depth in seconds                              |

### Methods / properties

- `start()` — `prepare_session` → read sfreq/channel count → `start_stream`,
  then spawn the poll thread. Raises if the board can't connect; the session
  is released on partial failure.
- `stop()` — stops the thread, `stop_stream`, `release_session` (idempotent
  enough to call after a failed `start()`).
- `read(n_samples=None, timeout=1.0)` — newest `(channels, n)` window, or
  `None` if fewer than `n` samples arrive within `timeout`.
- `sfreq`, `n_channels`, `channel_names`, `channel_units` (`[None, …]` —
  BrainFlow doesn't expose units), `dropped_samples` — valid after `start()`.
- Context manager (`with`) — `start()`/`stop()`.

## How it works

`start()` calls `BoardShim.prepare_session()`, reads the sampling rate
(`get_board_sampling_rate`) and row count (`BoardShim.get_num_rows`) for the
preset, then `start_stream()`. A daemon thread polls
`BoardShim.get_board_data(n, preset)` — which **pops** samples out of
BrainFlow's ring buffer — into the adapter's own `(channels, samples)`
buffer capped at `buffer_s` seconds. `read()` waits up to `timeout` for
enough samples, then returns the newest window.

## Board ids

`board_id` is any `brainflow.board_shim.BoardIds` member — e.g.
`CYTON_BOARD` (0), `GANGLION_BOARD` (1), `CYTON_DAISY_BOARD` (2),
`GANGLION_WIFI_BOARD` (4), `CYTON_WIFI_BOARD` (5), `MUSE_S_BOARD`,
`EMOTIBIT_BOARD`, `EXPLORE_8_CHAN_BOARD`. List them:

```python
from brainflow.board_shim import BoardIds

print([b for b in dir(BoardIds) if b.endswith("_BOARD")])
```

Channel count and sampling rate depend on the board **and** `preset`.

## Typical pairing

- Direct hardware access in scripts/notebooks.
- The BCI loop — `read()` windows feed preprocess → embed → decode
  directly, no file round-trip.
- Testing without hardware — `tests/` fakes `BoardShim`; the same trick
  replays synthetic data through the real code path.

## Testing

```bash
uv run pytest          # 4 tests, BoardShim faked — no hardware needed
uv run ruff check .
```

Coverage ≥ 80% enforced (`--cov-fail-under=80` in `check.sh`).

## Limits

- **No real-hardware tests** — serial paths, WiFi params, board presets and
  disconnect recovery are unverified against physical devices.
- `channel_names` are generic `ch0…chN`; BrainFlow doesn't expose electrode
  labels — channel order comes from board docs.
- `poll_samples` trades latency vs throughput — lower for real-time, higher
  for batch-ish reads.
- The pump thread exits on shim errors; restart `start()` after a dropout.
