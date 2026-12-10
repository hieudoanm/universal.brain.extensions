# packages/adapters — live acquisition

Acquisition adapters for Universal Brain Extensions: live EEG sources that stream into a common `(channels, samples)` float32 ring buffer, ready for the pipeline, engine functions or a future BCI decoder.

| Package      | Dist name                           | Module                      | Source class      | Backend                         |
| ------------ | ----------------------------------- | --------------------------- | ----------------- | ------------------------------- |
| `lsl/`       | `universal-brain-adapter-lsl`       | `universal_brain_lsl`       | `LslSource`       | Lab Streaming Layer (`pylsl`)   |
| `brainflow/` | `universal-brain-adapter-brainflow` | `universal_brain_brainflow` | `BrainflowSource` | BrainFlow (`BoardShim`)         |
| `openbci/`   | `universal-brain-adapter-openbci`   | `universal_brain_openbci`   | `OpenBCISource`   | BrainFlow presets + `ubci-list` |

All three expose the same interface — `start()`/`stop()` (or `with`), `read(n, timeout)` returning the newest `(channels, n)` window or `None`, `read_chunk()` returning a typed `universal_brain_contract.StreamChunk` (timestamps, channel names/types/units, events), and `sfreq`/`n_channels`/`channel_names`/`dropped_samples` properties. Buffering goes through the shared `RingBuffer` from `universal-brain-contract` (`packages/contract`) — one bounded ~30 s eviction policy for all adapters. `openbci` subclasses `BrainflowSource` with named board presets (`cyton`, `ganglion`, WiFi variants); `lsl` resolves any LSL stream, so it also covers OpenBCI GUI, FieldTrip, Muse and played-back recordings.

![BrainFlow adapter](../../assets/diagrams/png/03-adapter-brainflow.png)
![LSL adapter](../../assets/diagrams/png/04-adapter-lsl.png)
![OpenBCI adapter](../../assets/diagrams/png/05-adapter-openbci.png)

## Install

Each subdir is a standalone `uv` project — add as a path dependency:

```toml
# pyproject.toml
dependencies = ["universal-brain-adapter-lsl"]

[tool.uv.sources]
universal-brain-adapter-lsl = { path = "../universal.brain.extensions/packages/adapters/lsl" }
```

## Usage

```python
from universal_brain_lsl import LslSource

with LslSource(stream_name="OpenBCI_GUI", stream_type="EEG") as src:
    window = src.read(int(src.sfreq))          # 1 s of (channels, samples)
    chunk = src.read_chunk(int(src.sfreq))     # same window as StreamChunk
```

## Checks

```bash
cd packages/adapters/<name>
uv run pytest          # vendor SDKs are faked — no hardware needed
uv run ruff check .
```

Coverage ≥ 80% is enforced by `scripts/check.sh` (`--cov-fail-under=80`). Real serial/WiFi connections are untested — see each package's README for limits.
