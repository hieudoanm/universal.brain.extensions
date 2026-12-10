"""Tests for LslSource — pylsl is faked, no LSL stream needed."""

import time
from typing import ClassVar

import numpy as np
import pytest
from universal_brain_contract import RingBuffer, StreamChunk

from universal_brain_lsl import source as mod
from universal_brain_lsl.source import LslSource


class FakeChannel:
    def __init__(self, label, unit="microvolts", type="EEG"):
        self.label = label
        self.unit = unit
        self.type = type


class FakeInfo:
    nominal_srate = 250.0
    channels: ClassVar[list] = [
        FakeChannel("Fp1"),
        FakeChannel("Fp2"),
        FakeChannel("Cz"),
    ]


class FakeInfoZeroRate(FakeInfo):
    nominal_srate = 0.0  # irregular-rate stream — the historical bug case


class FakeInlet:
    instances: ClassVar[list] = []

    def __init__(self, info, **kwargs):
        self.info = info
        self.kwargs = kwargs
        self.opened = False
        self.closed = False
        self.calls = 0
        FakeInlet.instances.append(self)

    def open_stream(self):
        self.opened = True

    def close_stream(self):
        self.closed = True

    def pull_chunk(self, timeout=0.0, max_samples=0):
        self.calls += 1
        n = min(max_samples or 8, 8)
        # (samples, channels) like pylsl with as_numpy=True
        base = float(self.calls) * 1000.0
        return np.full((n, 3), float(self.calls)), base + np.arange(n)


@pytest.fixture
def fake_pylsl(monkeypatch):
    FakeInlet.instances.clear()
    monkeypatch.setattr(mod.pylsl, "resolve_streams", lambda **kw: [FakeInfo()])
    monkeypatch.setattr(mod.pylsl, "StreamInlet", FakeInlet)
    return FakeInlet


def test_start_resolves_and_reports_metadata(fake_pylsl):
    src = LslSource(stream_name="test", stream_type="EEG")
    src.start()
    try:
        assert src.sfreq == 250.0
        assert src.n_channels == 3
        assert src.channel_names == ["Fp1", "Fp2", "Cz"]
        assert src.channel_types == ["eeg"] * 3
        assert FakeInlet.instances[0].opened is True
    finally:
        src.stop()
    assert FakeInlet.instances[0].closed is True


def test_read_returns_newest_window(fake_pylsl):
    src = LslSource()
    src.start()
    try:
        window = src.read(16, timeout=2.0)
        assert window is not None
        assert window.shape[0] == 3
        assert window.shape[1] <= 16
        assert window.dtype == np.float32
    finally:
        src.stop()


def test_channel_units_from_stream(fake_pylsl):
    src = LslSource()
    src.start()
    try:
        assert src.channel_units == ["microvolts"] * 3
    finally:
        src.stop()


def test_dropped_samples_counted(fake_pylsl):
    src = LslSource()
    src._buf = RingBuffer(max_samples=100, max_seconds=30.0)
    src._push(np.zeros((3, 150), dtype=np.float32), None)
    assert src.dropped_samples == 50
    src._buf.clear()
    src._push(np.zeros((3, 10), dtype=np.float32), None)
    assert src.dropped_samples == 50


def test_no_stream_raises(fake_pylsl, monkeypatch):
    monkeypatch.setattr(mod.pylsl, "resolve_streams", lambda **kw: [])
    src = LslSource(stream_name="missing")
    with pytest.raises(RuntimeError, match="no LSL stream"):
        src.start()


def test_read_chunk_returns_stream_chunk(fake_pylsl):
    src = LslSource(stream_name="OpenBCI_GUI")
    src.start()
    try:
        chunk = src.read_chunk(16, timeout=2.0)
        assert isinstance(chunk, StreamChunk)
        assert chunk.data.shape[0] == 3
        assert chunk.timestamps is not None
        assert chunk.timestamps.shape == (chunk.data.shape[1],)
        assert chunk.sampling_rate == 250.0
        assert chunk.channel_names == ["Fp1", "Fp2", "Cz"]
        assert chunk.channel_types == ["eeg"] * 3
        assert chunk.units == ["microvolts"] * 3
        assert chunk.source_id == "OpenBCI_GUI"
        assert chunk.validate() == []
    finally:
        src.stop()


def test_read_chunk_timeout_returns_none(fake_pylsl):
    src = LslSource()
    src._running = False  # simulate stopped stream
    assert src.read_chunk(4, timeout=0.05) is None
    assert src.read(4, timeout=0.05) is None


def test_zero_rate_stream_start_has_no_sample_cap(fake_pylsl, monkeypatch):
    monkeypatch.setattr(mod.pylsl, "resolve_streams", lambda **kw: [FakeInfoZeroRate()])
    src = LslSource()
    src.start()
    try:
        # nominal_srate=0 → no fabricated sample cap; sfreq is estimated
        # from timestamps (historically this produced a 1-sample buffer)
        assert src._max_samples is None
        assert src.sfreq >= 0.0
    finally:
        src.stop()


def test_zero_nominal_sfreq_uses_time_eviction():
    """nominal_srate=0 must not collapse the buffer to ~1 sample."""
    src = LslSource(max_buffer_s=1.0)
    # two chunks of 100 samples, 1 s apart in stream time
    src._push(np.zeros((3, 100), dtype=np.float32), np.arange(0.0, 100.0))
    src._push(np.zeros((3, 100), dtype=np.float32), np.arange(100.0, 200.0))
    # newest ts = 199, horizon = 198 → chunk1 fully expired,
    # chunk2 trimmed to samples with ts >= 198 → 2 samples kept
    assert src.dropped_samples == 198
    assert src._buf.size == 2
    # sfreq estimated from timestamps: 99 samples / 99 s = 1 Hz
    assert src.sfreq == pytest.approx(1.0)


def test_time_eviction_keeps_within_horizon():
    src = LslSource(max_buffer_s=10.0)
    src._push(np.zeros((3, 50), dtype=np.float32), np.arange(0.0, 50.0))
    src._push(np.zeros((3, 50), dtype=np.float32), np.arange(50.0, 100.0))
    # span 99 s > 10 s buffer → oldest chunk dropped, newest kept whole
    # (its own span is 49 s > 10 s → partial trim to last 10 samples)
    assert src.dropped_samples > 0
    assert src._buf.size <= 50


def test_chunk_count_fallback_without_timing():
    src = LslSource()
    src._max_samples = None
    for _ in range(600):
        src._push(np.zeros((1, 1), dtype=np.float32), None)
    # no timestamps and no rate → bounded by chunk-count fallback
    assert src._buf.n_chunks <= 512
    assert src.dropped_samples > 0


def test_state_transitions_and_error_reporting(fake_pylsl):
    src = LslSource()
    assert src.state == "idle"
    src.start()
    try:
        assert src.state == "running"
    finally:
        src.stop()
    assert src.state == "stopped"


def test_consumer_read_new_is_incremental():
    """M1: consumer().read_new delivers each sample once; snapshots don't consume."""
    src = LslSource()
    src._push(np.ones((3, 10), dtype=np.float32), np.arange(10.0))
    cons = src.consumer()
    r1 = cons.read_new(timeout=0.2)
    assert r1.chunk.data.shape == (3, 10)
    assert r1.chunk.timestamps is not None
    assert r1.first_sequence == 0 and r1.next_sequence == 10
    assert r1.contiguous and r1.dropped_samples == 0

    # snapshot read_chunk must not move the consumer cursor
    snap = src.read_chunk(5, timeout=0.05)
    assert snap is not None and snap.n_samples == 5
    assert cons.read_new(timeout=0.05) is None

    src._push(np.zeros((3, 5), dtype=np.float32), np.arange(10.0, 15.0))
    r2 = cons.read_new(timeout=0.2)
    assert r2.first_sequence == 10 and r2.next_sequence == 15
    assert r2.chunk.n_samples == 5


def test_consumers_are_independent():
    src = LslSource()
    src._push(np.ones((3, 10), dtype=np.float32), np.arange(10.0))
    a, b = src.consumer(), src.consumer()
    ra = a.read_new(timeout=0.2)
    rb = b.read_new(timeout=0.2)
    assert ra.next_sequence == rb.next_sequence == 10
    assert b.read_new(timeout=0.05) is None


def test_pump_error_is_observable(fake_pylsl, monkeypatch):
    class BrokenInlet(FakeInlet):
        def pull_chunk(self, timeout=0.0, max_samples=0):
            raise RuntimeError("stream died")

    monkeypatch.setattr(mod.pylsl, "StreamInlet", BrokenInlet)
    src = LslSource()
    src.start()
    try:
        deadline = time.monotonic() + 5.0
        while src.state != "error" and time.monotonic() < deadline:
            time.sleep(0.01)
        assert src.state == "error"
        assert isinstance(src.last_error, RuntimeError)
        assert "stream died" in str(src.last_error)
    finally:
        src.stop()
