---
order: 3
title: Streaming reliability
---

# Streaming reliability

How live acquisition data flows from an adapter to windowed inference, and
what happens when the stream misbehaves. This page describes the implemented
contract; see the status notes at the end for what is and isn't validated.

## Data path

```text
adapter (LSL / BrainFlow / OpenBCI)
  └─ RingBuffer            bounded chunk FIFO, per-sample sequence numbers
       └─ StreamConsumer   one cursor per consumer → incremental reads
            └─ StreamRead  chunk + first/next_sequence + dropped + contiguous
                 └─ StreamWindower   sliding windows, epoch/segment tracking
                      └─ infer_chunk    → UB processor → pooled embedding
```

- `stream.read` is a **snapshot** — it returns the newest retained samples
  and consumes nothing. Two callers can read the same data.
- `stream.read_new` / `StreamConsumer.read_new` is **incremental** — each
  sample is delivered to that consumer's cursor exactly once, oldest first.
  The first call returns the full retained backlog.

## Sample loss

`RingBuffer` enforces three caps in order: `max_seconds` (time-based),
`max_samples`, `max_chunks`. Caps are **hard** — they apply even when chunks
carry no timestamps, and eviction is reported, never silent:

- A consumer that falls behind eviction sees a **sequence gap** on its next
  read: `dropped_samples > 0` and `contiguous == false`, with
  `first_sequence` jumping past the missing range.
- `stream.state` exposes buffer depth, `dropped` totals and `last_error`.

## Timestamps, epochs and segments

- `timestamps` are seconds on the **source clock** — they may be arbitrary
  (LSL clock offsets are preserved, not rebased).
- Out-of-order arrivals within `reorder_tolerance_s` (default 0.25 s) are
  sorted into place and counted as `out_of_order` anomalies.
- A backward jump beyond the tolerance is a **clock reset**: the windower
  splits epochs, preserves already-completed windows, discards the
  incomplete tail, and starts a new `stream_segment`. Timestamps are never
  sorted across a reset.
- Duplicate (`d == 0`) and forward-jump (`d > 1.5·dt`) diffs are counted as
  `duplicate`/`gap` anomalies.

**Epoch vs segment.** A clock reset creates a new _epoch_ (`stream_epoch`
increments) _and_ a new segment. A timestamp gap under `gap_policy="split"`
creates a new _segment_ (`stream_segment` increments,
`segment_reason="timestamp_gap"`) but stays in the same epoch — the clock
keeps running, only continuity broke. Sequence gaps, metadata changes and
the `segment` discontinuity policy also bump the segment without touching
the epoch. `segment_reason` records which mechanism started the current
segment: `initial`, `clock_reset`, `timestamp_gap`, `sequence_gap`,
`metadata_change`, `discontinuity` or `reset`.

## Window discontinuity policies

No emitted window ever contains samples from both sides of a reported
discontinuity — in **both** timestamp and timestamp-free (samples) modes.
Sequence gaps are enforced inside `StreamWindower` itself, so direct
`push()` callers are protected too, not only `stream.infer`.

`stream.infer(..., on_discontinuity=...)` — acquisition-level policy,
governed by what the _buffer consumer_ reports (lost samples,
non-contiguous sequences):

| Policy            | Behaviour                                                                                                                                     |
| ----------------- | --------------------------------------------------------------------------------------------------------------------------------------------- |
| `discard_pending` | Default. Discard incomplete pending samples, resume in the same segment. Pending _events_ are kept — they stay valid on the continuing clock. |
| `stop`            | Raise `StreamDiscontinuityError` — inference terminates on a gap.                                                                             |
| `segment`         | Like `discard_pending` but bumps the provenance segment (`segment_reason="discontinuity"`).                                                   |

`gap_policy` (windower-level, `StreamWindower`) governs _timestamp holes
inside the buffered samples_ — a different layer that `on_discontinuity`
cannot override:

| Policy   | Behaviour                                                                                                                                                                                                                             |
| -------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `split`  | **Default** (`StreamWindower` and `stream.infer`). Discard windows spanning the gap, drop the dead pre-gap pending, realign the window grid to the first post-gap sample, and start a new segment (`segment_reason="timestamp_gap"`). |
| `reject` | Discard discontinuity-affected windows; the segment continues — post-gap windows that align to the grid still emit under the same `stream_segment`.                                                                                   |
| `allow`  | Emit windows anyway with `timing_clean=False` — the caller explicitly accepts gaps.                                                                                                                                                   |

Recovery is normal: after a discontinuity the stream resumes producing
valid windows; nothing resets the whole session.

## Marker alignment and event identity

- LSL marker streams are merged by `LslCoordinator` into `Event`s with
  **stable unique IDs** and **half-open coverage intervals**
  `[onset, onset + duration)`. IDs survive chunk → window → JSON
  serialization (`stream.read`/`read_new` emit `events[].id`).
- A point event at `t` belongs to window `[start, end)` iff
  `start <= t < end` — an event exactly on the right boundary is excluded,
  exactly on the left boundary is included. Deterministic, no double-count.
- Events overlapping N windows appear in all N with their original
  stream-clock `onset` preserved.
- **Epoch isolation:** events are bound to the segment that produced them.
  An event can never attach to a window from a different epoch — even when
  a clock reset reuses identical timestamps. On a detected signal clock
  reset the coordinator drops marker events at or below the old time
  horizon (ambiguous — they could annotate either epoch) and counts
  `epoch_resets`; markers beyond the horizon survive.
- **Reconnect dedupe:** a re-opened marker inlet replays its buffered
  backlog; already-delivered `(onset, label)` pairs are skipped, so
  reconnection never duplicates events.
- If the marker stream disconnects, signal windows continue and simply
  carry no events — labels are honestly absent, never fabricated. The
  coordinator degrades marker reads without killing the signal pump, and
  `start()` is idempotent; reconnects get a fresh consumer.

## Channel metadata consistency

`channel_names` / `channel_types` / `units` / `sampling_rate` are part of
every `StreamChunk`. If they change mid-stream the windower treats it as a
segment break: completed windows keep their original metadata, pending
samples are discarded, and `metadata_changes` is counted — samples are
never relabelled under new channel names.

## Provenance

Every emitted window carries `metadata` fields:

- `stream_segment` — continuous-segment index.
- `stream_epoch` — clock-epoch index (bumped only on clock resets).
- `segment_reason` — what started the current segment.
- `seq_min` / `seq_max` — the buffer sequence range the window covers.
- `timing_clean` — whether the window's intervals were anomaly-free
  (flagged intervals _and_ coverage holes both count as unclean).
- `dropped_samples_before` — cumulative buffer-overflow drops prior to
  this window.

`stream.infer` results add `window.start_s`/`end_s`, `window.epoch`,
`window.segment_reason`, `event_ids`, latency breakdown, and the session's
discontinuity log (`stream.state` → `discontinuities`).

`stream.state` diagnostics expose: buffer depth and `dropped` totals,
`consumer_next_sequence`, `stream_dropped_samples`, `discarded_pending_samples`,
`discontinuities` (each with sequence range, drop count and timestamp),
`segment`/`epoch`/`segment_reason`, `metadata_changes`, resolved `mode`,
`rejected_windows`, `timing_anomalies` (`gap`, `duplicate`, `out_of_order`,
`clock_reset`, `rate_change`, `sequence_gap`), and — for `lsl-coord` —
`epoch_resets`, `marker_error`/`degraded` and `n_events`.

## Minimal workflow

```python
from universal_brain_engine.models import streaming

# 1. connect — signal + marker streams merged by the coordinator
res = streaming.connect("lsl-coord", {"signal_name": "OpenBCI_GUI",
                                      "marker_name": "Markers"})
sid = res["stream_id"]

# 2. incremental reads carry signal chunks + marker events (with ids)
read = streaming.read_new(sid, samples=512)
for ev in read["read"]["chunk"]["events"]:
    print(ev["id"], ev["label"], ev["onset"])

# 3. a timestamp gap under gap_policy="split" (default) ends the segment:
#    windows before the gap keep stream_segment=N, windows after get N+1
#    with segment_reason="timestamp_gap". on_discontinuity="segment" does
#    the same for buffer-level sequence gaps.

# 4. run inference — the result carries full window provenance
out = streaming.infer(sid, "tiny", "eeg", window_s=8.0,
                      on_discontinuity="segment")
print(out["window"]["segment"], out["window"]["segment_reason"],
      out["window"]["epoch"], out["window"]["event_ids"])

# 5. inspect diagnostics any time
print(streaming.state(sid)["timing_anomalies"],
      streaming.state(sid)["discontinuities"])
```

## Validation guarantees and limitations

- Experiments support explicit `validation` strategies (`random`,
  `stratified`, `group`, `group_kfold`, `temporal`) with recorded
  train/test indices; unsatisfiable requests fail clearly rather than
  silently degrading. Temporal splits enforce a minimum embargo derived
  from window/hop overlap.
- Groups come from window `subject_id`/`session_id` when the source
  provides them (`unknown` otherwise).

## Status

| Claim                                            | Status                                                           |
| ------------------------------------------------ | ---------------------------------------------------------------- |
| Incremental reads, sequence tracking, caps       | Implemented, unit-tested                                         |
| Discontinuity policies + epoch/segment handling  | Implemented, unit + e2e-tested (simulated)                       |
| Event epoch isolation + ID serialization         | Implemented, unit-tested (`test_stream.py`, `test_streaming.py`) |
| Marker alignment, lifecycle, reconnect dedupe    | Implemented, simulated-stream tested (`test_coordinator.py`)     |
| Real-checkpoint inference on recorded EEG        | Optional manual test (`UB_MODEL_E2E=1`, `test_model_e2e.py`)     |
| Buffer overflow / gap / reset / metadata failure | Injected deterministically in `test_e2e_stream.py`               |
| Physical hardware (LSL/BrainFlow/OpenBCI)        | **Not validated** — adapter paths tested with fakes only         |
| Real-time BCI readiness                          | **Not claimed** — offline-style windowed inference only          |
| Scientific evaluation                            | **Not performed** — synthetic/simulated data only                |
