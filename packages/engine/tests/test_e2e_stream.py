"""M6 acceptance: complete simulated-EEG workflow, end to end.

Simulated 200 Hz / 8-channel acquisition with a separate marker stream →
per-consumer incremental reads → timestamp-aware windower → inference
(stubbed processor/encoder — the real UB checkpoint path is covered by
``test_infer_chunk_runs_and_reports_latency``) → event-derived labels →
grouped/stratified experiment → provenance record.

Proves: valid stream data, marker synchronisation, exactly-once sample
delivery, correct window boundaries, event alignment, metadata survival,
honest label dropping, and explicit validation-strategy failures.
"""

import itertools
import json

import numpy as np
import pytest
from universal_brain_contract import Event, RingBuffer
from universal_brain_contract.consumer import StreamConsumer

from universal_brain_engine.experiments import runner
from universal_brain_engine.models import stream
from universal_brain_engine.models.inference import _encoders, _processors

SFREQ = 200.0
N_CH = 8
DURATION_S = 20.0
N_PER_CHUNK = int(SFREQ)  # 1 s chunks, like LslCoordinator emits
N_SAMPLES = int(SFREQ * DURATION_S)  # 4000
# marker onsets (s) → label; windows are 2 s with 1 s hop, so each point
# marker lands in exactly the two windows whose [start, start+2) covers it
MARKERS = {2.5: "cue-A", 7.5: "cue-B", 12.5: "cue-A", 17.5: "cue-B"}


class SimulatedSource:
    """Deterministic stand-in for ``LslCoordinator`` output.

    ``feed()`` appends one 1 s chunk per call (data + timestamps into the
    RingBuffer, marker events into a side list the ``events_fn`` serves —
    the same contract the real coordinator produces).
    """

    def __init__(self):
        self._buf = RingBuffer(max_seconds=30.0)
        self._t = 0.0
        self._events: list[Event] = []
        self._meta = {
            "sampling_rate": SFREQ,
            "channel_names": [f"eeg{i}" for i in range(N_CH)],
            "channel_types": ["eeg"] * N_CH,
            "units": ["V"] * N_CH,
            "source_id": "sim-eeg",
            "subject_id": "sim-subject-01",
            "session_id": "sim-session-01",
            "metadata": {"simulated": True},
        }

    def feed(self) -> bool:
        """Append the next 1 s chunk; False when the stream is exhausted."""
        if self._t >= DURATION_S - 1e-9:
            return False
        rng = np.random.default_rng(int(self._t * SFREQ))
        data = rng.normal(size=(N_CH, N_PER_CHUNK)).astype(np.float32)
        ts = self._t + np.arange(N_PER_CHUNK) / SFREQ
        self._buf.append(data, ts)
        t0, t1 = float(ts[0]), float(ts[-1])
        for onset, label in MARKERS.items():
            if t0 <= onset <= t1:
                self._events.append(Event(onset=onset, label=label))
        self._t = float(ts[-1]) + 1.0 / SFREQ
        return True

    def consumer(self) -> StreamConsumer:
        return StreamConsumer(
            buffer_fn=lambda: self._buf,
            meta_fn=lambda: self._meta,
            events_fn=self._events_fn,
        )

    def _events_fn(self, read) -> list[Event]:
        ts = read.timestamps
        if ts is None or ts.size == 0:
            return []
        t0, t1 = float(ts[0]), float(ts[-1])
        return [e for e in self._events if t0 <= e.onset <= t1]


def _stub_encoder():
    import torch

    class P:
        device = torch.device("cpu")

    class Enc:
        def parameters(self):
            return iter([P()])

        def __call__(self, **_):
            return torch.zeros(1, 4, 8)

    _processors[("tiny", "eeg")] = lambda *a, **kw: {"x": kw.get("starts")}
    _encoders[("tiny", "eeg")] = Enc()


def test_e2e_simulated_eeg_workflow(tmp_path):
    src = SimulatedSource()
    consumer = src.consumer()
    windower = stream.StreamWindower(
        window_s=2.0, sfreq=SFREQ, overlap=0.5, mode="timestamps"
    )

    # ---- §5 incremental reading: every sample exactly once --------------
    windows = []
    delivered = 0
    first_seq = None
    fed = 0
    while True:
        read = consumer.read_new(n_samples=N_PER_CHUNK, timeout=0.2)
        if read is None:
            if src.feed():
                fed += 1
                continue
            break
        if first_seq is None:
            first_seq = read.first_sequence
        assert read.contiguous
        assert read.first_sequence + read.chunk.n_samples == read.next_sequence
        assert read.first_sequence == delivered or delivered == 0
        delivered = read.next_sequence
        windows.extend(windower.push(read.chunk))
    assert fed == int(DURATION_S)
    assert delivered - first_seq == N_SAMPLES  # all 4000 samples, once
    assert windower.timing_anomalies == {
        "gap": 0,
        "duplicate": 0,
        "out_of_order": 0,
        "clock_reset": 0,
        "rate_change": 0,
        "sequence_gap": 0,
    }

    # ---- §6 windowing: 2 s windows, 50% overlap → 19 windows ------------
    assert len(windows) == 19  # starts 0..18 s, hop 1 s
    assert all(w.n_samples == 400 for w in windows)
    assert all(w.sampling_rate == SFREQ for w in windows)
    assert all(w.channel_names == [f"eeg{i}" for i in range(N_CH)] for w in windows)
    assert all(w.subject_id == "sim-subject-01" for w in windows)
    assert all(w.session_id == "sim-session-01" for w in windows)
    for a, b in itertools.pairwise(windows):
        assert b.timestamps[0] > a.timestamps[0]

    # ---- §7/8 inference (stubbed UB) + event-derived labels --------------
    _stub_encoder()
    pooled_rows, labels, groups, starts = [], [], [], []
    for w in windows:
        res = stream.infer_chunk(w, "tiny", "eeg", duration=2.0)
        pooled_rows.append(res["pooled"][0])
        ev = [e.label for e in w.events]
        labels.append(ev[0] if ev else None)
        groups.append(w.subject_id or "unknown")
        starts.append(float(w.timestamps[0]))

    # each 2.5/7.5/12.5/17.5 marker → exactly 2 windows → 8 labelled
    labelled = [(w, l) for w, l in zip(windows, labels, strict=True) if l]
    assert len(labelled) == 8
    assert {l for _, l in labelled} == {"cue-A", "cue-B"}
    # marker at 2.5 s → windows starting at 1.0 and 2.0 s
    cue_a_starts = sorted(float(w.timestamps[0]) for w, l in labelled if l == "cue-A")
    assert cue_a_starts == [1.0, 2.0, 11.0, 12.0]
    cue_b_starts = sorted(float(w.timestamps[0]) for w, l in labelled if l == "cue-B")
    assert cue_b_starts == [6.0, 7.0, 16.0, 17.0]

    # ---- §9 experiment: honest drops + explicit validation ---------------
    pooled = tmp_path / "sim__tiny__eeg_mean.npy"
    np.save(pooled, np.asarray(pooled_rows, dtype=np.float32))
    # _meta_for() derives the sidecar name from the pooled filename
    (tmp_path / "sim__tiny__eeg_meta.json").write_text(
        json.dumps({"starts": starts, "duration": 2.0, "recording": None})
    )

    rec = runner.run_experiment(
        str(tmp_path),
        str(pooled),
        labels=labels,
        groups=groups,
        validation="stratified",
        model="svc",
    )
    assert rec["n_windows"] == 8  # labelled windows kept
    assert rec["n_dropped"] == 11  # 19 windows − 8 labelled, dropped honestly
    assert rec["n_labels"] == 2
    assert rec["synthetic"] is False
    assert rec["validation"]["strategy"] == "stratified"
    assert rec["metrics"]["accuracy"] is not None
    # provenance: recording info absent but embedding + validation recorded
    assert "validation" in rec and "train_indices" in rec["validation"]

    # single simulated subject → grouped validation must fail clearly
    with pytest.raises(ValueError, match="group ids"):
        runner.run_experiment(
            str(tmp_path),
            str(pooled),
            labels=labels,
            groups=groups,
            validation="group_kfold",
            model="svc",
        )


# ---------------------------------------------------------------------------
# §10 failure injection — deterministic, no sleeps, no real hardware
# ---------------------------------------------------------------------------


class FaultySource:
    """Manual deterministic source for failure injection.

    Unlike ``SimulatedSource`` the caller controls the clock, the buffer
    (replaceable → generation reset) and the metadata dict (mutable →
    channel changes), and can gate marker delivery (disconnect).
    """

    def __init__(self, sfreq=SFREQ, n_ch=N_CH, max_seconds=30.0):
        self._buf = RingBuffer(max_seconds=max_seconds)
        self._meta = {
            "sampling_rate": sfreq,
            "channel_names": [f"eeg{i}" for i in range(n_ch)],
            "channel_types": ["eeg"] * n_ch,
            "units": ["V"] * n_ch,
            "source_id": "faulty-eeg",
            "subject_id": "subj-01",
            "session_id": "sess-01",
            "metadata": {"injected": True},
        }
        self._pending_events: list[Event] = []
        self._events_enabled = True
        self._clock = 0.0
        self._sfreq = sfreq
        self._n_ch = n_ch

    @property
    def meta(self):
        return self._meta

    def feed(self, n=N_PER_CHUNK) -> tuple[float, float]:
        """Append the next chunk on the source clock → (t0, t1)."""
        t0 = self._clock
        ts = t0 + np.arange(n) / self._sfreq
        rng = np.random.default_rng(round(t0 * self._sfreq) % (2**32))
        data = rng.normal(size=(self._n_ch, n)).astype(np.float32)
        self._buf.append(data, ts)
        self._clock = float(ts[-1]) + 1.0 / self._sfreq
        return float(ts[0]), float(ts[-1])

    def jump_clock(self, seconds: float) -> None:
        self._clock += seconds

    def reset_clock(self, t: float = 0.0) -> None:
        self._clock = t

    def restart(self) -> None:
        """New buffer (generation bump) + new clock — signal restart."""
        self._buf = RingBuffer(max_seconds=30.0)
        self._clock = 0.0

    def marker(self, onset: float, label: str = "mk") -> None:
        self._pending_events.append(Event(onset=onset, label=label))

    def gate_events(self, enabled: bool) -> None:
        self._events_enabled = enabled

    def consumer(self) -> StreamConsumer:
        return StreamConsumer(
            buffer_fn=lambda: self._buf,
            meta_fn=lambda: self._meta,
            events_fn=self._events_fn,
        )

    def _events_fn(self, read) -> list[Event]:
        ts = read.timestamps
        if (
            not self._events_enabled
            or ts is None
            or ts.size == 0
            or not self._pending_events
        ):
            return []
        t1 = float(ts[-1])
        out = [e for e in self._pending_events if e.onset <= t1]
        self._pending_events = [e for e in self._pending_events if e.onset > t1]
        return out


def _drain(consumer: StreamConsumer, windower) -> list:
    """Read everything buffered and push through the windower."""
    windows = []
    while True:
        read = consumer.read_new(n_samples=N_PER_CHUNK, timeout=0.05)
        if read is None:
            return windows
        windows.extend(windower.push(read.chunk))


def _timed_windower(**kw):
    return stream.StreamWindower(
        window_s=2.0, sfreq=SFREQ, overlap=0.5, mode="timestamps", **kw
    )


def test_e2e_failure_injection_buffer_overflow_and_timestamps():
    """Buffer overflow → reported discontinuity → gap rejection → recovery."""
    src = FaultySource(max_seconds=5.0)  # 1000-sample retention @200 Hz
    consumer = src.consumer()
    w = _timed_windower()

    # bind the cursor, then overflow the buffer (10 s into a 5 s buffer)
    src.feed()
    assert _drain(consumer, w) is not None
    for _ in range(10):
        src.feed()
    windows = []
    saw_loss = False
    while True:
        read = consumer.read_new(n_samples=N_PER_CHUNK, timeout=0.05)
        if read is None:
            break
        if read.dropped_samples > 0 or not read.contiguous:
            saw_loss = True
        windows.extend(w.push(read.chunk))
    assert saw_loss  # overflow was reported, not silently bridged
    assert w.timing_anomalies["gap"] >= 1

    # recovery: 6 more clean seconds → only full, clean, correctly-sized windows
    for _ in range(6):
        src.feed()
        windows.extend(_drain(consumer, w))
    post = [x for x in windows if float(x.timestamps[0]) >= 12.0]
    assert post, "stream did not recover after the discontinuity"
    assert all(x.n_samples == 400 for x in post)
    assert all(x.metadata.get("timing_clean") for x in post)

    # timestamp gap (clock jumps forward 10 s, no eviction)
    src.jump_clock(10.0)
    for _ in range(6):
        src.feed()
    windows = _drain(consumer, w)
    assert w.timing_anomalies["gap"] >= 2
    assert all(x.n_samples == 400 for x in windows)

    # clock reset on the SAME buffer: timestamps restart at 0
    src.reset_clock(0.0)
    for _ in range(6):
        src.feed()
    windows = _drain(consumer, w)
    assert w.timing_anomalies["clock_reset"] >= 1
    assert w.segment >= 1
    # post-reset windows carry the new (small) timestamps, fully sized
    reset_windows = [x for x in windows if float(x.timestamps[-1]) < 6.0]
    assert reset_windows
    assert all(x.n_samples == 400 for x in reset_windows)


def test_e2e_failure_injection_markers_metadata_and_restart():
    src = FaultySource()
    consumer = src.consumer()
    w = _timed_windower()

    # --- marker exactly on a chunk boundary (t = 4.0 s) ------------------
    # chunks are [t, t+1) so onset 4.0 is chunk B's first sample; half-open
    # window rule → windows starting at 3.0 and 4.0, never 2.0
    for _ in range(4):
        src.feed()
    src.marker(4.0, "boundary")
    for _ in range(6):
        src.feed()
    windows = _drain(consumer, w)
    labelled = [
        float(x.timestamps[0])
        for x in windows
        if any(e.label == "boundary" for e in x.events)
    ]
    assert sorted(labelled) == [3.0, 4.0]

    # --- marker-stream disconnect: honest label loss, stream continues ---
    # markers queued before the outage; reads/windows proceed without them
    src.marker(11.0, "lost")
    src.marker(12.0, "lost2")
    src.gate_events(False)
    for _ in range(6):  # clock ~10 -> ~16; covering windows all emit here
        src.feed()
        _drain(consumer, w)
    src.gate_events(True)
    src.marker(20.0, "kept")
    for _ in range(6):
        src.feed()
    windows = _drain(consumer, w)
    lost = [x for x in windows if any(e.label.startswith("lost") for e in x.events)]
    kept = [x for x in windows if any(e.label == "kept" for e in x.events)]
    assert lost == []  # markers during disconnect were honestly dropped
    assert kept  # stream recovered and later markers align normally

    # --- channel metadata change → segment break, names follow ----------
    seg_before = w.segment
    names_before = {tuple(x.channel_names) for x in windows}
    src.meta["channel_names"] = [f"eegX{i}" for i in range(N_CH)]
    for _ in range(6):
        src.feed()
    windows2 = _drain(consumer, w)
    assert w.metadata_changes >= 1
    assert w.segment > seg_before
    new_names = {tuple(x.channel_names) for x in windows2}
    assert new_names == {tuple(f"eegX{i}" for i in range(N_CH))}
    # earlier windows kept their original names — no retroactive rewrite
    assert names_before == {tuple(f"eeg{i}" for i in range(N_CH))}

    # --- signal-stream restart: generation bump → StreamResetError ------
    from universal_brain_contract import StreamResetError

    src.restart()
    for _ in range(2):
        src.feed()
    with pytest.raises(StreamResetError):
        consumer.read_new(n_samples=N_PER_CHUNK, timeout=0.05)
    consumer = src.consumer()  # fresh consumer for the new acquisition
    windows3 = _drain(consumer, w)
    assert w.timing_anomalies["clock_reset"] >= 1  # new clock epoch
    assert all(x.n_samples == 400 for x in windows3)
