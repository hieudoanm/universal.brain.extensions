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

## Timestamps and epochs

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

## Window discontinuity policies

No emitted window ever contains samples from both sides of a reported
discontinuity — in **both** timestamp and timestamp-free (samples) modes.
Sequence gaps are enforced inside `StreamWindower` itself, so direct
`push()` callers are protected too, not only `stream.infer`.

`stream.infer(..., on_discontinuity=...)`:

| Policy            | Behaviour                                                         |
| ----------------- | ----------------------------------------------------------------- |
| `discard_pending` | Default. Discard incomplete pending samples, resume in place.     |
| `stop`            | Raise `StreamDiscontinuityError` — inference terminates on a gap. |
| `segment`         | Like `discard_pending` but bumps the provenance segment counter.  |

`gap_policy` (window-level, `StreamWindower`) controls windows whose
_timestamps_ contain a hole: `reject` (default-safe, discard), `split`
(default — also drop the incomplete pre-gap tail and realign the grid),
`allow` (emit anyway — the caller explicitly accepts gaps).

Recovery is normal: after a discontinuity the stream resumes producing
valid windows; nothing resets the whole session.

## Marker alignment and event identity

- LSL marker streams are merged by `LslCoordinator` into `Event`s with
  **stable unique IDs** and **half-open coverage intervals**
  `[onset, onset + duration)`.
- A point event at `t` belongs to window `[start, end)` iff
  `start <= t < end` — an event exactly on the right boundary is excluded,
  exactly on the left boundary is included. Deterministic, no double-count.
- Events overlapping N windows appear in all N with their original
  stream-clock `onset` preserved.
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

- `stream_segment` — segment index (bumped on clock epochs, metadata
  changes and `segment` discontinuity policy).
- `seq_min` / `seq_max` — the buffer sequence range the window covers.
- `timing_clean` — whether the window's intervals were anomaly-free.

`stream.infer` results add `window.start_s`/`end_s`, latency breakdown, and
the session's discontinuity log (`stream.state` → `discontinuities`).

## Validation guarantees and limitations

- Experiments support explicit `validation` strategies (`random`,
  `stratified`, `group`, `group_kfold`, `temporal`) with recorded
  train/test indices; unsatisfiable requests fail clearly rather than
  silently degrading. Temporal splits enforce a minimum embargo derived
  from window/hop overlap.
- Groups come from window `subject_id`/`session_id` when the source
  provides them (`unknown` otherwise).

## Status

| Claim                                            | Status                                                   |
| ------------------------------------------------ | -------------------------------------------------------- |
| Incremental reads, sequence tracking, caps       | Implemented, unit-tested                                 |
| Discontinuity policies + epoch handling          | Implemented, unit + e2e-tested (simulated)               |
| Marker alignment, coordinator lifecycle          | Implemented, unit + simulated-stream tested              |
| Buffer overflow / gap / reset / metadata failure | Injected deterministically in `test_e2e_stream.py`       |
| Physical hardware (LSL/BrainFlow/OpenBCI)        | **Not validated** — adapter paths tested with fakes only |
| Real-time BCI readiness                          | **Not claimed** — offline-style windowed inference only  |
| Scientific evaluation                            | **Not performed** — synthetic/simulated data only        |
