"""Tests for BrainflowSource — BoardShim is faked, no hardware needed."""

from typing import ClassVar

import numpy as np
import pytest

from universal_brain_brainflow import source as mod
from universal_brain_brainflow.source import BrainflowSource


class FakeShim:
    """Minimal BoardShim stand-in: emits a ramp on each get_board_data call."""

    instances: ClassVar[list] = []

    def __init__(self, board_id, params):
        self.board_id = board_id
        self.params = params
        self.started = False
        self.released = False
        self.calls = 0
        FakeShim.instances.append(self)

    def prepare_session(self):
        pass

    def start_stream(self, *a, **k):
        self.started = True

    def stop_stream(self):
        self.started = False

    def release_session(self):
        self.released = True

    def get_board_sampling_rate(self, preset=0):
        return 250

    @staticmethod
    def get_num_rows(board_id, preset=0):
        return 8

    def get_board_data(self, num_samples, preset=0):
        self.calls += 1
        start = self.calls * num_samples
        return np.tile(np.arange(start, start + num_samples, dtype=np.float64), (8, 1))


@pytest.fixture
def fake_shim(monkeypatch):
    FakeShim.instances.clear()
    monkeypatch.setattr(mod, "BoardShim", FakeShim)
    return FakeShim


def test_metadata_after_start(fake_shim):
    src = BrainflowSource(0, serial_port="/dev/null")
    src.start()
    try:
        assert src.sfreq == 250.0
        assert src.n_channels == 8
        assert src.channel_names[:2] == ["ch0", "ch1"]
    finally:
        src.stop()
    shim = FakeShim.instances[0]
    assert shim.started is False and shim.released is True


def test_read_returns_newest_window(fake_shim):
    src = BrainflowSource(0)
    src.start()
    try:
        window = src.read(64, timeout=2.0)
        assert window is not None
        assert window.shape == (8, 64)
        assert window.dtype == np.float32
    finally:
        src.stop()


def test_read_times_out_with_no_data(monkeypatch):
    monkeypatch.setattr(mod, "BoardShim", FakeShim)
    monkeypatch.setattr(FakeShim, "get_board_data", lambda self, n, p=0: None)
    src = BrainflowSource(0)
    src.start()
    try:
        assert src.read(16, timeout=0.05) is None
    finally:
        src.stop()


def test_dropped_samples_counted(fake_shim):
    src = BrainflowSource(0)
    src._max_samples = 100
    src._push(np.zeros((8, 150), dtype=np.float32))
    assert src.dropped_samples == 50
    # buffer drained → push under capacity drops nothing
    with src._lock:
        src._chunks.clear()
        src._size = 0
    src._push(np.zeros((8, 10), dtype=np.float32))
    assert src.dropped_samples == 50


def test_channel_units_unknown(fake_shim):
    src = BrainflowSource(0)
    assert src.channel_units == []
    src.start()
    try:
        assert src.channel_units == [None] * 8
    finally:
        src.stop()


def test_params_forwarded_to_shim(fake_shim):
    src = BrainflowSource(
        0, serial_port="/dev/ttyUSB0", mac_address="AA:BB", ip_address="10.0.0.2"
    )
    src.start()
    try:
        p = FakeShim.instances[0].params
        assert p.serial_port == "/dev/ttyUSB0"
        assert p.mac_address == "AA:BB"
        assert p.ip_address == "10.0.0.2"
    finally:
        src.stop()
