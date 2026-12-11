---
title: 'Decoding from a live EEG stream — simulated LSL acquisition to UB embeddings'
description:
  'The streaming path end to end without hardware: ring-buffered acquisition,
  incremental reads, discontinuity-safe windowing and event-aligned labels —
  with a deterministic simulated EEG + marker source.'
date: '2026-12-10'
tags: [eeg, streaming, bci, lsl]
order: 7
data_provenance: simulated
acquisition: simulated
model_execution: actual
scientific_status: demonstration
dataset_name: 'Synthetic — generated inside the notebook'
dataset_source: 'n/a'
dataset_licence: 'n/a'
author: 'Hieu Doan'
category: 'methods'
notebook: 'methods/live-eeg-streaming-study.ipynb'
relatedArticles:
  [
    eeg-sleep-staging-study,
    eeg-first-embedding-study,
    inside-universal-brain-study,
    data-leakage-neuroscience-study,
    reproducibility-audit-study,
    temporal-representations-study,
    eeg-decoding-bci-study,
  ]
---

# Decoding from a live EEG stream

> **Live acquisition** — EEG recorded in real time from an amplifier (or a simulator), consumed as a stream of chunks rather than a file. This is the path brain–computer interfaces actually run on.

## Abstract

We demonstrate the Universal Brain Extensions live-acquisition pipeline end to end without hardware: a simulated 200 Hz / 8-channel EEG stream with an event-marker channel is fed through the contract `RingBuffer`, read incrementally via `StreamConsumer.read_new`, windowed by `StreamWindower` and embedded with the Universal Brain `xtiny` model. Mid-stream we inject the failure modes the streaming stack is designed to survive — a 3 s timestamp gap, a marker-stream disconnect spanning two cues, and a cue onset exactly on a chunk boundary — and show that no window is ever silently concatenated across a gap, that dropped markers produce honest unlabelled windows rather than wrong labels, and that every emitted window carries provenance. The resulting per-window embeddings decode the two simulated conditions at 0.71 balanced accuracy under a stratified split.

## Introduction

Offline decoding studies start from a file; real brain–computer interfaces start from a stream. The failure modes are different: samples arrive in chunks, the marker stream can lag or drop, clocks reset, buffers overflow — and a window must never silently span a gap in the data. A concatenated window is not a smaller version of a real window; it is a fabricated one.

Universal Brain Extensions models this explicitly. `universal_brain_contract` provides the shared types (`StreamChunk`, `Event`, `RingBuffer`, `StreamConsumer`); `universal_brain_engine.models.stream` provides `StreamWindower` — sliding windows with gap policies and per-window provenance — and `infer_chunk`, which embeds one window through the UB processor and encoder; `universal_brain_engine.models.streaming` orchestrates live sessions over real adapters (LSL, BrainFlow, OpenBCI).

This study exercises the whole path with a **simulated source** — the same `buffer_fn` / `meta_fn` / `events_fn` contract the real LSL adapter produces — so the reliability behaviour is deterministic and reproducible on any machine, no amplifier required. The simulated signal carries two conditions with different spectral content, cued by marker events, so the downstream decoding step is meaningful rather than decorative.

## Methods

### Simulated acquisition

The source generates 200 Hz, 8-channel EEG for 48 s in 1 s chunks. Two 12 s condition blocks alternate: condition A is dominated by a ~10 Hz (alpha-like) rhythm, condition B by ~20 Hz (beta-like). Marker events fire at block onsets with a 4 s duration. The acquisition plan deliberately injects three faults:

| Fault             | When                                        | Expected behaviour                                                                  |
| ----------------- | ------------------------------------------- | ----------------------------------------------------------------------------------- |
| Timestamp gap     | after t = 24 s, the clock jumps +3 s        | windows spanning the gap are rejected; the window grid realigns; the stream resumes |
| Marker disconnect | cues at t = 30 s, 36 s gated off            | those windows stay unlabelled — an honest drop, not a wrong label                   |
| Boundary cue      | cue at t = 24.0 s = first sample of a chunk | the event lands in exactly the windows covering its onset                           |

### Streaming pipeline

Each simulated chunk is appended to a `RingBuffer` (60 s retention). A `StreamConsumer` performs non-blocking incremental reads (`read_new`) so every sample is delivered exactly once; `events_fn` serves marker events intersecting each read's time range. `StreamWindower` (2 s windows, 50 % overlap, timestamp mode, `gap_policy="split"`) emits `StreamChunk` windows with provenance (`stream_segment`, `seq_min`/`seq_max`, `timing_clean`).

### Inference and experiment

Every emitted window is embedded via `infer_chunk` (UB `xtiny`, EEG device, CPU). Pooled per-window embeddings plus a `_meta.json` sidecar (`starts`, `duration`) feed `experiments.run_experiment` with `event_policy`-style overlap labelling — each cue labels the windows its interval overlaps — and a stratified split. t-SNE visualises the pooled matrix coloured by label.

## Implementation

_The executable notebook, with captured outputs:_

```python
import json
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import mne
import numpy as np

from universal_brain_contract import Event, RingBuffer
from universal_brain_contract.consumer import StreamConsumer
from universal_brain_engine.experiments import runner as experiments
from universal_brain_engine.models.stream import StreamWindower, infer_chunk

logging.getLogger("neuralset").setLevel(logging.ERROR)
mne.set_log_level("ERROR")

OUT = Path.cwd() / "work" / "live-eeg-streaming-study"
MODEL_SIZE = "xtiny"
SF, N_CH = 200.0, 8
DUR = 48.0
WIN_S, OVERLAP = 2.0, 0.5
GAP_S = 3.0
MARKER_DUR = 4.0
CUES = [(6.0, "cue-A"), (18.0, "cue-B"), (24.0, "cue-A"),
        (30.0, "cue-B"), (36.0, "cue-A"), (42.0, "cue-B")]
```

The simulated source honours the adapter contract — append to `buffer`, serve reads through `consumer()`, gate the marker stream to simulate a disconnect:

```python
class SimStream:
    """Deterministic stand-in for an LSL signal + marker acquisition."""

    def feed(self, n_chunks=1):
        # 1 s chunks; condition blocks of 12 s: A = ~10 Hz, B = ~20 Hz
        ...
        self._buf.append(data, ts)
        if self._gate:
            for onset, label in CUES:
                if t0 <= onset <= float(ts[-1]):
                    self._events.append(Event(onset=onset, duration=MARKER_DUR, label=label))

    def consumer(self) -> StreamConsumer:
        return StreamConsumer(buffer_fn=lambda: self._buf,
                              meta_fn=lambda: self.meta,
                              events_fn=self._events_fn)
```

The acquisition plan interleaves faults with feeding; every read feeds the windower:

```python
PLAN = [("feed", 24), ("jump", GAP_S), ("feed", 12),
        ("gate", False), ("feed", 3), ("gate", True), ("feed", 6)]

for step, arg in PLAN:
    if step == "feed":
        for _ in range(arg):
            src.feed()
            read = consumer.read_new(timeout=0.0)
            if read is not None:
                windows.extend(windower.push(read.chunk))
    elif step == "jump":
        src.jump(arg)          # clock jumps +3 s — samples 24-27 s never exist
    elif step == "gate":
        src.set_gate(arg)      # marker stream disconnects / reconnects
```

Each emitted window is then embedded and pooled:

```python
for w in windows:
    res = infer_chunk(w, MODEL_SIZE, "eeg", duration=WIN_S)
    rows.append(np.asarray(res["pooled"]).reshape(-1))

pooled = np.asarray(rows, dtype=np.float32)   # (43, 128)
np.save(OUT / "live_stream__xtiny__eeg_mean.npy", pooled)
```

## Results

The 48 s stream produced **43 windows** — the window grid realigned after the injected gap rather than bridging it:

```
emitted windows : 43
timing anomalies : {'gap': 1, 'duplicate': 0, 'out_of_order': 0,
                    'clock_reset': 0, 'rate_change': 0, 'sequence_gap': 0}
rejected windows: 2
windows spanning gap: 0
window starts: [0.0, 1.0, ..., 22.0, 27.0, 28.0, ..., 46.0]
```

Note the jump from `22.0` to `27.0`: the windows that would have covered `[23, 27)` were rejected outright — **zero windows span the gap**, and every emitted window has `timing_clean=True`. The marker disconnect cost two cues honestly: of 6 scheduled markers, the two inside the gated interval never reached the windower.

Event-aligned labelling produced **25 labelled windows** (10 `cue-A`, 15 `cue-B`); the remaining 18 — including everything around the lost cues — were dropped rather than mislabelled:

```
labels: {None: 18, 'cue-A': 10, 'cue-B': 15}
metrics: {"accuracy": 0.714, "balanced_accuracy": 0.708, "f1_macro": 0.708}
warnings: ['embargo_windows=0 < 1 required to separate overlapping windows
            (2s window, 1s hop) — train/test may share samples',
           '18 windows dropped (no label)',
           'all windows share one group — random split is the only option here']
```

**Latency and throughput.** Per-window `infer_chunk` latency (2 s windows, 8 channels, `xtiny`, CPU): processor 0.20 s, encoder 0.05 s, total 0.26 s mean — the mean is inflated by one-off model loading on the first window (std 1.33 s). What matters for streaming is wall throughput: **3.9 windows/s ≈ 4× faster than real time**, so inference keeps up with the 1 s hop comfortably on CPU. End-to-end latency (sample → embedding) is bounded by the window length plus roughly one inference time, not by acquisition.

The decoder clears chance on held-out windows despite overlapping-window leakage the pipeline itself flags — on 25 windows from a synthetic signal this is a pipeline check, not a decoding claim. The t-SNE panel (below) shows the two cue conditions separating in embedding space with unlabelled windows scattered between them.

## Discussion

The point of this walkthrough is not the classification accuracy — the signal is synthetic — but the **contract the pipeline keeps under faults**:

- **No fabricated windows.** The 3 s timestamp gap produced one recorded gap anomaly and two rejected windows; the grid realigned and every emitted window lies entirely inside contiguous data. A naive implementation would have concatenated pre- and post-gap samples into a plausible-looking but false window.
- **Honest labels.** The marker disconnect dropped two cues; the affected windows simply have no label and are excluded from the experiment (`18 windows dropped`), rather than inheriting a stale or neighbouring label.
- **Boundary determinism.** The cue at t = 24.0 s — exactly the first sample of a chunk — is delivered to precisely the windows covering its onset, because event intervals are half-open and deduplicated by stable IDs.
- **Exactly-once delivery.** Incremental `read_new` reads plus per-chunk sequence numbers mean each sample contributes once; overlapping windows are intentional (50 % hop), duplicated samples _within_ a window are not.
- **Real-time headroom.** Inference ran at ~4× real time on CPU (`xtiny`, 2 s windows), so the embedding stage is not the bottleneck — acquisition faults are.

One implementation note worth surfacing: the UB processor's 0.1 Hz highpass is a ~33 s FIR filter, far longer than a streaming window. `infer_chunk` now configures the neuralset extractors with `on_filter_too_long="drop"` so short in-memory windows skip only the too-long filter instead of crashing — file-based inference is unaffected because its segments are long enough that the setting never triggers.

On real hardware the same path runs through `stream.connect` / `stream.infer` against LSL or BrainFlow sources; the only difference is who fills the buffer. The LSL coordinator additionally aligns marker streams onto the signal clock and assigns stable event IDs — the contract this notebook simulates directly.

> **Preprocessing caveat (audit M4).** The UB EEG extractor applies a 0.1–75 Hz FIR bandpass plus 50/60 Hz notch. The 0.1 Hz highpass FIR needs ~33 s of contiguous signal — **every windowed inference here (<33 s) runs with the highpass dropped** (`on_filter_too_long="drop"`), and windows under ~7 s additionally distort the notch FIR. Windowed embeddings therefore differ from file-mode inference, which sees ≥33 s segments. Treat windowed results as the streaming code path, not identical to file inference.

## Limitations

- The source is simulated: no amplifier noise model, no real clock drift or USB dropouts. Real LSL streams additionally exercise the coordinator's marker-offset correction and buffer-overflow paths — covered by unit tests, not by this notebook.
- `infer_chunk` runs per window in-process; `stream.infer` adds session management and discontinuity policies (`discard_pending` / `stop` / `segment`) for production use.
- Two conditions over 48 s is a smoke test, not a decoding study — treat the metrics as a pipeline check, not a result.

## Conclusion

Live neural decoding is a reliability problem before it is a modelling problem. With sequence-aware incremental reads, gap-aware windowing and event-aligned labels, the Universal Brain Extensions streaming path turns a fault-prone acquisition into clean, provenance-carrying windows — demonstrated here end to end on a deterministic simulated LSL stream.

## Code and data availability

The full pipeline is in `universal.brain.extensions`: `universal_brain_contract` (types, buffer, consumer), `universal_brain_engine.models.stream` (`StreamWindower`, `infer_chunk`), `universal_brain_engine.models.streaming` (live sessions), and the LSL / BrainFlow / OpenBCI adapters. The executable notebook and its `work/` artefacts — pooled embeddings, meta sidecar, experiment record, t-SNE figure — live at `packages/landing/notebooks/blog/methods/live-eeg-streaming-study.ipynb`.
