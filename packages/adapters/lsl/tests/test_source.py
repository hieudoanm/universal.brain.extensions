"""Tests for LslSource — pylsl is faked, no LSL stream needed."""

from typing import ClassVar

import numpy as np
import pytest

from universal_brain_lsl import source as mod
from universal_brain_lsl.source import LslSource


class FakeChannel:
    def __init__(self, label, unit="microvolts"):
        self.label = label
        self.unit = unit


class FakeInfo:
    nominal_srate = 250.0
    channels: ClassVar[list] = [
        FakeChannel("Fp1"),
        FakeChannel("Fp2"),
        FakeChannel("Cz"),
    ]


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
        return np.full((n, 3), float(self.calls)), np.arange(n)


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
    src._max_samples = 100
    src._push(np.zeros((3, 150), dtype=np.float32))
    assert src.dropped_samples == 50
    with src._lock:
        src._chunks.clear()
        src._size = 0
    src._push(np.zeros((3, 10), dtype=np.float32))
    assert src.dropped_samples == 50


def test_no_stream_raises(fake_pylsl, monkeypatch):
    monkeypatch.setattr(mod.pylsl, "resolve_streams", lambda **kw: [])
    src = LslSource(stream_name="missing")
    with pytest.raises(RuntimeError, match="no LSL stream"):
        src.start()
