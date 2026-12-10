"""LslCoordinator tests — simulated signal + marker LSL streams (M4)."""

import time
from typing import ClassVar

import numpy as np
import pytest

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
