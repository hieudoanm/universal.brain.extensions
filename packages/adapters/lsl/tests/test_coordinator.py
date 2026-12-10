"""LslCoordinator tests — simulated signal + marker LSL streams (M4)."""

import time
from typing import ClassVar

import numpy as np
import pytest
from universal_brain_contract import Event

from universal_brain_lsl import coordinator as coord_mod
from universal_brain_lsl.coordinator import LslCoordinator

SFREQ = 200.0


class FakeChannel:
    def __init__(self, label, unit="microvolts", type="EEG"):
        self.label = label
        self.unit = unit
        self.type = type


class FakeSignalInfo:
    nominal_srate = SFREQ
    channels: ClassVar[list] = [FakeChannel("Cz"), FakeChannel("Pz")]


class FakeMarkerInfo:
    nominal_srate = 0.0
    channels: ClassVar[list] = [FakeChannel("marker", type="Markers")]


class FakeSignalInlet:
    """200 Hz two-channel signal; timestamps advance 5 ms per sample."""

    instances: ClassVar[list] = []

    def __init__(self, info, **kwargs):
        self.info = info
        self.kwargs = kwargs
        self._t = 0.0
        self.opened = False
        self.closed = False
        FakeSignalInlet.instances.append(self)

    def open_stream(self):
        self.opened = True

    def close_stream(self):
        self.closed = True

    def time_correction(self):
        return 0.0

    def pull_chunk(self, timeout=0.0, max_samples=0):
        # ~8x real-time: 8 samples per 5 ms → virtual clock advances 8 s/s
        # so tests see seconds of stream without waiting real seconds
        n = min(max_samples or 8, 8)
        time.sleep(0.005)
        data = np.random.default_rng(0).normal(size=(n, 2))
        ts = self._t + np.arange(n) / SFREQ
        self._t = float(ts[-1]) + 1.0 / SFREQ
        return data, ts


class FakeMarkerInlet:
    """Marker stream replaying a scripted list of (label, local_time)."""

    script: ClassVar[list] = []
    offset: ClassVar[float] = 0.0
    instances: ClassVar[list] = []

    def __init__(self, info, **kwargs):
        self.info = info
        self._queue = list(FakeMarkerInlet.script)
        self.opened = False
        self.closed = False
        FakeMarkerInlet.instances.append(self)

    def open_stream(self):
        self.opened = True

    def close_stream(self):
        self.closed = True

    def time_correction(self):
        return FakeMarkerInlet.offset

    def pull_chunk(self, timeout=0.0, max_samples=0):
        if not self._queue:
            return None, None
        n = min(max_samples or 16, len(self._queue), 16)
        batch = self._queue[:n]
        del self._queue[:n]
        # marker stream timestamps are in *its own* clock; the offset
        # simulates a different clock domain corrected by time_correction
        return (
            [[label] for label, _lt in batch],
            [lt - FakeMarkerInlet.offset for _label, lt in batch],
        )


def _make_inlet(info, **kwargs):
    if isinstance(info, FakeMarkerInfo):
        return FakeMarkerInlet(info, **kwargs)
    return FakeSignalInlet(info, **kwargs)


@pytest.fixture
def fake_pylsl(monkeypatch):
    FakeSignalInlet.instances.clear()
    FakeMarkerInlet.instances.clear()
    FakeMarkerInlet.script = []
    FakeMarkerInlet.offset = 0.0
    monkeypatch.setattr(
        coord_mod.pylsl,
        "resolve_streams",
        lambda **kw: (
            [FakeMarkerInfo()] if kw.get("type") == "Markers" else [FakeSignalInfo()]
        ),
    )
    monkeypatch.setattr(coord_mod.pylsl, "StreamInlet", _make_inlet)
    return FakeMarkerInlet


def _wait_for(cond, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if cond():
            return True
        time.sleep(0.01)
    return False


def _drain_events(coord, n_samples=400, max_reads=100):
    """Pull incremental reads; return {label: onset} across all chunks."""
    consumer = coord.consumer()
    found = {}
    for _ in range(max_reads):
        read = consumer.read_new(n_samples=n_samples, timeout=0.3)
        if read is None:
            break
        for e in read.chunk.events:
            found[e.label] = e.onset
    return found


def test_coordinator_attaches_marker_events(fake_pylsl):
    """M4 acceptance core: markers at known times land on signal chunks."""
    FakeMarkerInlet.script = [("cue-A", 2.5), ("cue-B", 7.0)]
    coord = LslCoordinator(signal_name="sig", marker_name="mrk")
    coord.start()
    try:
        assert _wait_for(lambda: coord._buf.size > 2000)
        labels = _drain_events(coord)
        assert labels["cue-A"] == pytest.approx(2.5)
        assert labels["cue-B"] == pytest.approx(7.0)
    finally:
        coord.stop()
    assert coord.state == "stopped"


def test_coordinator_events_filtered_to_read_span(fake_pylsl):
    """An event appears only on reads whose time span covers its onset."""
    FakeMarkerInlet.script = [("cue-A", 2.5)]
    coord = LslCoordinator(signal_name="sig", marker_name="mrk")
    coord.start()
    try:
        assert _wait_for(lambda: coord._buf.size > 2000)
        consumer = coord.consumer()
        covering = []
        for _ in range(60):
            read = consumer.read_new(n_samples=400, timeout=0.3)  # 2 s reads
            if read is None:
                break
            ts = read.chunk.timestamps
            has = any(e.label == "cue-A" for e in read.chunk.events)
            if has:
                assert ts[0] <= 2.5 <= ts[-1]
                covering.append((float(ts[0]), float(ts[-1])))
        # exactly the reads spanning t=2.5 carry the event — a 2 s read
        # grid means at most a couple of adjacent reads can cover it
        assert covering, "cue-A never attached to a covering read"
        assert all(t0 <= 2.5 <= t1 for t0, t1 in covering)
    finally:
        coord.stop()


def test_coordinator_without_markers_still_streams(fake_pylsl, monkeypatch):
    monkeypatch.setattr(
        coord_mod.pylsl,
        "resolve_streams",
        lambda **kw: [] if kw.get("type") == "Markers" else [FakeSignalInfo()],
    )
    coord = LslCoordinator(signal_name="sig")
    coord.start()
    try:
        assert _wait_for(lambda: coord._buf.size > 100)
        read = coord.consumer().read_new(timeout=1.0)
        assert read is not None
        assert read.chunk.events == []
        assert read.chunk.n_channels == 2
    finally:
        coord.stop()


def test_coordinator_marker_clock_offset_applied(fake_pylsl):
    """Marker timestamps are corrected into the local clock domain."""
    FakeMarkerInlet.offset = 0.002  # marker clock runs 2 ms fast
    FakeMarkerInlet.script = [("m1", 1.0)]
    coord = LslCoordinator(signal_name="sig", marker_name="mrk")
    coord.start()
    try:
        assert _wait_for(lambda: coord.n_events >= 1)
        # inlet emits lt - offset; coordinator adds offset → local = 1.0
        assert coord._events[0].onset == pytest.approx(1.0)
    finally:
        coord.stop()


# ---- §4: deterministic event alignment + lifecycle ------------------------


def test_events_in_half_open_intervals():
    """Boundary convention is [t0, t1): an event exactly at a read edge
    belongs to exactly one adjacent interval — never both, never neither."""
    coord = LslCoordinator(signal_name="sig")  # no start needed for _events_in
    coord._events.extend(
        [
            Event(onset=0.0, label="at-start"),
            Event(onset=0.999, label="inside"),
            Event(onset=1.0, label="at-edge"),
            Event(onset=2.0, label="next-edge"),
        ]
    )
    first = coord._events_in(0.0, 1.0)
    second = coord._events_in(1.0, 2.0)
    third = coord._events_in(2.0, 3.0)
    assert [e.label for e in first] == ["at-start", "inside"]
    assert [e.label for e in second] == ["at-edge"]
    assert [e.label for e in third] == ["next-edge"]
    # no event appears in two intervals
    all_ids = [e.label for e in first + second + third]
    assert len(all_ids) == len(set(all_ids))


def test_span_covers_last_sample_plus_dt():
    """Coverage end is last_ts + dt so boundary events are not lost."""
    coord = LslCoordinator(signal_name="sig")
    ts = np.array([0.0, 0.005, 0.010])
    t0, t1 = coord._span(ts)
    assert t0 == 0.0 and t1 == pytest.approx(0.015)


def test_duplicate_payloads_get_distinct_ids(fake_pylsl):
    """Two identical markers are distinct events — payload is not identity."""
    FakeMarkerInlet.script = [("same", 1.0), ("same", 1.0), ("same", 3.0)]
    coord = LslCoordinator(signal_name="sig", marker_name="mrk")
    coord.start()
    try:
        assert _wait_for(lambda: coord.n_events >= 3)
        ids = [e.id for e in coord._events]
        assert len(set(ids)) == 3
        assert all(i and i.startswith("mrk-") for i in ids)
        # identical onsets+labels remain separate events
        onsets = [e.onset for e in coord._events]
        assert onsets.count(1.0) == 2
    finally:
        coord.stop()


def test_marker_failure_degrades_not_kills(fake_pylsl, monkeypatch):
    """Marker pull failure → degraded state; signal keeps streaming."""
    FakeMarkerInlet.script = [("m1", 1.0)]
    coord = LslCoordinator(signal_name="sig", marker_name="mrk")
    coord.start()
    try:
        assert _wait_for(lambda: coord.n_events >= 1)

        def boom(self, **kw):
            raise RuntimeError("marker stream died")

        monkeypatch.setattr(FakeMarkerInlet, "pull_chunk", boom)
        assert _wait_for(lambda: coord.degraded, timeout=5.0)
        assert coord.marker_error is not None
        assert coord.state == "running"  # lifecycle unaffected
        # signal acquisition still works while markers are down
        read = coord.consumer().read_new(timeout=2.0)
        assert read is not None and read.chunk.n_samples > 0
    finally:
        coord.stop()


def test_marker_reconnect_recovers(fake_pylsl, monkeypatch):
    """After a marker failure the coordinator re-resolves and resumes."""
    FakeMarkerInlet.script = [("m1", 1.0), ("m2", 60.0)]
    coord = LslCoordinator(signal_name="sig", marker_name="mrk")
    coord.start()
    try:
        assert _wait_for(lambda: coord.n_events >= 1)
        calls = {"fail": True}
        real_pull = FakeMarkerInlet.pull_chunk

        def flaky(self, **kw):
            if calls["fail"]:
                raise RuntimeError("transient")
            return real_pull(self, **kw)

        monkeypatch.setattr(FakeMarkerInlet, "pull_chunk", flaky)
        assert _wait_for(lambda: coord.degraded, timeout=5.0)
        # heal the stream and force the next retry immediately
        calls["fail"] = False
        coord._marker_retry_at = 0.0
        assert _wait_for(lambda: not coord.degraded, timeout=8.0)
        assert coord.marker_error is None
    finally:
        coord.stop()


def test_lifecycle_idempotent(fake_pylsl):
    coord = LslCoordinator(signal_name="sig", marker_name="mrk")
    coord.start()
    coord.start()  # second start is a no-op
    pumps = [
        t for t in __import__("threading").enumerate() if t.name == "lsl-coordinator"
    ]
    assert len(pumps) == 1
    coord.stop()
    coord.stop()  # second stop is a no-op
    assert coord.state == "stopped"
    # stop before ever starting is safe
    LslCoordinator(signal_name="sig").stop()


# ---- §F (v1.2): epoch isolation + reconnect dedupe ------------------------


def test_signal_clock_reset_drops_ambiguous_events(fake_pylsl):
    """F1: a signal clock reset while markers stay connected must not let
    old-epoch events re-attach — onsets at/below the old horizon are
    ambiguous and dropped; future markers survive."""
    FakeMarkerInlet.script = [("pre", 1.0), ("post", 50.0)]
    coord = LslCoordinator(signal_name="sig", marker_name="mrk")
    coord.start()
    try:
        assert _wait_for(lambda: coord.n_events >= 2)
        assert _wait_for(lambda: coord._buf.size > 1000)  # ~5 s virtual
        inlet = coord._signal._inlet
        assert inlet is not None
        # rewind the source clock — next pulls look like a new epoch
        inlet._t -= 30.0
        assert _wait_for(lambda: coord.epoch_resets >= 1, timeout=8.0)
        labels = [e.label for e in coord._events]
        assert "pre" not in labels  # ambiguous old-epoch event dropped
        assert "post" in labels  # future marker (onset > horizon) survives
        # and it is never re-served on post-reset reads
        consumer = coord.consumer()
        seen = set()
        for _ in range(30):
            read = consumer.read_new(n_samples=400, timeout=0.2)
            if read is None:
                break
            seen.update(e.label for e in read.chunk.events)
        assert "pre" not in seen
    finally:
        coord.stop()


def test_marker_reconnect_does_not_duplicate_events(fake_pylsl, monkeypatch):
    """F5: a re-opened marker inlet replays its backlog — already-delivered
    markers must not be appended twice."""
    FakeMarkerInlet.script = [("m1", 1.0), ("m2", 60.0)]
    coord = LslCoordinator(signal_name="sig", marker_name="mrk")
    coord.start()
    try:
        assert _wait_for(lambda: coord.n_events >= 2)
        # kill the marker stream, then heal — the new inlet instance
        # replays the whole script (FakeMarkerInlet._queue is per-instance)
        real_pull = FakeMarkerInlet.pull_chunk
        calls = {"fail": True}

        def flaky(self, **kw):
            if calls["fail"]:
                raise RuntimeError("marker stream died")
            return real_pull(self, **kw)

        monkeypatch.setattr(FakeMarkerInlet, "pull_chunk", flaky)
        assert _wait_for(lambda: coord.degraded, timeout=8.0)
        calls["fail"] = False
        coord._marker_retry_at = 0.0
        assert _wait_for(lambda: not coord.degraded, timeout=8.0)
        # let the replayed backlog drain through the pump
        time.sleep(0.5)
        labels = [e.label for e in coord._events]
        assert sorted(labels) == ["m1", "m2"]  # exactly once each
        ids = [e.id for e in coord._events]
        assert len(set(ids)) == len(ids)
    finally:
        coord.stop()
