# universal-brain-contract

Shared neural-data contract for Universal Brain Extensions — the typed representation that flows between acquisition adapters, the engine and the pipeline. Single source of truth; numpy-only, zero heavy dependencies.

## What it provides

| Export        | Kind      | Purpose                                                                                                                                                                                                                           |
| ------------- | --------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `StreamChunk` | dataclass | One window of neural data plus everything needed to interpret it: `(channels, samples)` float32 array, optional timestamps, sampling rate, per-channel names/types/units, events, subject/session/source IDs, free-form metadata. |
| `Event`       | dataclass | A point or interval marker (`onset`, `duration`, `label`) on the chunk's time base — seconds, same clock as `timestamps`.                                                                                                         |
| `RingBuffer`  | class     | Bounded, thread-safe FIFO of `(channels, samples)` chunks shared by all adapters — one eviction policy, explicit `dropped` accounting, non-consuming `newest()` reads.                                                            |

## Conventions (the contract's rules)

- `StreamChunk.data` is always `(channels, samples)` float32 — the layout every adapter already produces. Consumers needing another layout call `as_array()` explicitly; never implicitly.
- `timestamps` are seconds on the source's own clock; `None` means the source provides no timing — adapters must not fabricate one.
- `sampling_rate` is nominal Hz or `None` when unknown (an LSL stream may report `nominal_srate=0`).
- `channel_names`/`channel_types`/`units` are parallel to `data` rows; an empty list means "unknown", a non-empty list must match `n_channels` exactly. `channel_types` uses MNE-style labels (`eeg`, `emg`, `ecg`, `stim`, `eog`, `misc`, …).
- `subject_id`/`session_id`/`source_id` are opaque provenance identifiers; `None`/`""` means unavailable.
- **Missing metadata is preserved as missing — never fabricated.**
- `StreamChunk.validate()` returns a list of problems (empty = well-formed); callers decide whether problems are fatal.

## RingBuffer eviction policy

In priority order: **time-based** (`max_seconds` + timestamps) → **sample-cap** (`max_samples`) → **chunk-count fallback** (`max_chunks`, default 512). `newest(n)` is non-consuming — the window stays buffered for subsequent reads, matching the adapters' documented `read()` semantics.

## Who uses it

- `packages/adapters/*` — every `Source` exposes `read_chunk()` returning `StreamChunk | None`, and buffers through `RingBuffer`.
- `packages/engine` — path dependency for typed chunk handling.
- `packages/pipeline` — transitively via engine.

## Develop

```bash
uv sync
uv run pytest      # tests/
uv run ruff check .
```

Python `==3.15.2` (`.python-version` + `requires-python`); ruff clean; CI builds the wheel alongside the other packages (`scripts/check.sh` runs the local gates).
