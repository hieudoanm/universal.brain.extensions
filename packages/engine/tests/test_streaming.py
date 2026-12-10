"""Tests for models/streaming.py — the adapter→engine session bridge.

Adapters are optional installs, so tests inject a fake source class via
``_source_class`` rather than faking whole adapter packages.
"""

import threading
import time
from typing import ClassVar

import numpy as np
import pytest
from universal_brain_contract import RingBuffer, StreamChunk
from universal_brain_contract.consumer import StreamConsumer

from universal_brain_engine.models import streaming


class FakeSource:
    """Minimal Source-interface stand-in that streams canned chunks."""

    def __init__(
        self,
        sfreq=100.0,
        n_ch=4,
        chunk_samples=50,
        auto_feed=True,
        feed_interval=0.01,
        **_kw,
    ):
        self._sfreq = sfreq
        self._n_ch = n_ch
        self._chunk_samples = chunk_samples
        self._auto_feed = auto_feed
        self._feed_interval = feed_interval
        self._buf = RingBuffer(max_samples=10000)
        self._state = "idle"
        self._error = None
        self.started = False
        self.stopped = False
        self._t = 0.0
        self._feed_stop: threading.Event | None = None
        self._feed_thread: threading.Thread | None = None

    # metadata ---------------------------------------------------------
    @property
    def sfreq(self):
        return self._sfreq

    @property
    def n_channels(self):
        return self._n_ch

    channel_names: ClassVar[list[str]] = [f"ch{i}" for i in range(4)]
    channel_types: ClassVar[list[str]] = ["eeg"] * 4
    channel_units: ClassVar[list[str]] = ["V"] * 4

    @property
    def dropped_samples(self):
        return self._buf.dropped

    @property
    def buffer(self):
        return self._buf

    @property
    def state(self):
        return self._state

    @property
    def last_error(self):
        return self._error

    # lifecycle ----------------------------------------------------------
    def start(self):
        self.started = True
        self._state = "running"
        if self._auto_feed:
            self._feed_stop = threading.Event()
            self._feed_thread = threading.Thread(
                target=self._feed, daemon=True, name="fake-source-feed"
            )
            self._feed_thread.start()

    def stop(self):
        self.stopped = True
        self._state = "stopped"
        if self._feed_stop is not None:
            self._feed_stop.set()
        if self._feed_thread is not None:
            self._feed_thread.join(timeout=1.0)
            self._feed_thread = None

    # streaming ----------------------------------------------------------
    def _feed(self):
        while self._feed_stop is not None and not self._feed_stop.is_set():
            self._push_sine()
            self._feed_stop.wait(self._feed_interval)

    def _push_sine(self):
        data = np.random.default_rng(0).normal(size=(self._n_ch, self._chunk_samples))
        ts = self._t + np.arange(self._chunk_samples) / self._sfreq
        self._t = float(ts[-1]) + 1.0 / self._sfreq
        self._buf.append(data, ts)

    def read_chunk(self, n_samples=None, timeout=1.0):
        if self._buf.size == 0:
            self._push_sine()
        n = n_samples or self._buf.size
        newest = self._buf.newest(n)
        if newest is None:
            return None
        data, ts = newest
        return StreamChunk(
            data=data,
            timestamps=ts,
            sampling_rate=self._sfreq,
            channel_names=list(self.channel_names),
            channel_types=list(self.channel_types),
            units=list(self.channel_units),
            source_id="fake",
        )

    def consumer(self):
        return StreamConsumer(buffer_fn=lambda: self._buf, meta_fn=self._meta)

    def _meta(self):
        return {
            "sampling_rate": self._sfreq,
            "channel_names": list(self.channel_names),
            "channel_types": list(self.channel_types),
            "units": list(self.channel_units),
            "events": [],
            "source_id": "fake",
            "metadata": {},
        }


@pytest.fixture
def fake_adapter(monkeypatch):
    monkeypatch.setattr(streaming, "_source_class", lambda _name: FakeSource)
    streaming.disconnect_all()
    yield FakeSource
    streaming.disconnect_all()


def test_adapters_reports_availability():
    res = streaming.adapters()
    assert set(res["adapters"]) == {"lsl", "lsl-coord", "brainflow", "openbci"}
    for info in res["adapters"].values():
        assert "available" in info and "install" in info


def test_connect_state_read_disconnect(fake_adapter):
    res = streaming.connect("lsl", {"stream_name": "test", "auto_feed": False})
    assert res["stream_id"].startswith("lsl_")
    assert res["state"] == "running"
    assert res["sfreq"] == 100.0
    assert res["n_channels"] == 4

    st = streaming.state(res["stream_id"])
    assert st["buffer"]["samples"] == 0  # nothing read yet
    assert st["channel_types"] == ["eeg"] * 4

    out = streaming.read(res["stream_id"], samples=25)
    chunk = out["chunk"]
    assert chunk["n_samples"] == 25
    assert chunk["sampling_rate"] == 100.0
    assert len(chunk["data"]) == 4
    assert len(chunk["timestamps"]) == 25
    assert out["state"]["buffer"]["samples"] > 0

    disc = streaming.disconnect(res["stream_id"])
    assert disc["disconnected"] is True
    src = list(streaming._sessions.values())
    assert src == []


def test_unknown_stream_raises():
    with pytest.raises(KeyError, match="no active stream"):
        streaming.state("nope")


def test_disconnect_idempotent():
    assert streaming.disconnect("ghost")["disconnected"] is False


def test_connect_unknown_adapter():
    with pytest.raises(ValueError, match="unknown adapter"):
        streaming.connect("not-an-adapter")


def test_infer_stream_window(fake_adapter, monkeypatch):
    """stream.infer composes windower + infer_chunk end to end."""
    res = streaming.connect("brainflow", {"board_id": 0})
    sid = res["stream_id"]

    calls = {}

    def fake_infer(chunk, size, device, **kw):
        calls["n_samples"] = chunk.n_samples
        calls["sfreq"] = chunk.sampling_rate
        return {
            "tokens": np.zeros((1, 3, 8), dtype=np.float32),
            "pooled": np.ones((1, 8), dtype=np.float32),
            "token_dim": 8,
            "device": device,
            "model_size": size,
            "window_duration_s": kw.get("duration") or 8.0,
            "sfreq": chunk.sampling_rate,
            "n_channels": chunk.n_channels,
            "compute_device": "cpu",
            "torch_version": "test",
            "latency": {"total_s": 0.01},
        }

    monkeypatch.setattr("universal_brain_engine.models.stream.infer_chunk", fake_infer)
    out = streaming.infer(sid, "tiny", "eeg", window_s=0.5, max_wait_s=5.0)
    assert out["pooled"] == [1.0] * 8
    assert out["token_dim"] == 8
    assert calls["n_samples"] == 50  # 0.5 s @ 100 Hz
    assert out["windower"]["emitted_windows"] >= 1
    assert out["adapter"]["state"] == "running"
    streaming.disconnect(sid)


def test_infer_times_out_without_data(fake_adapter):
    res = streaming.connect("lsl", {"auto_feed": False})
    sid = res["stream_id"]
    with pytest.raises(TimeoutError, match="no complete"):
        streaming.infer(sid, "tiny", "eeg", window_s=8.0, max_wait_s=0.2)
    streaming.disconnect(sid)


def test_read_new_delivers_each_sample_once(fake_adapter):
    """M1: incremental reads never redeliver; snapshots don't consume."""
    res = streaming.connect("lsl")
    sid = res["stream_id"]
    src = streaming._sessions[sid]["source"]

    # let the feeder accumulate a backlog
    deadline = time.monotonic() + 2.0
    while src.buffer.size < 200 and time.monotonic() < deadline:
        time.sleep(0.01)

    # snapshot read does not consume the consumer cursor
    snap = streaming.read(sid, samples=10)
    assert snap["chunk"]["n_samples"] == 10

    first = streaming.read_new(sid, timeout=1.0)
    assert first["read"] is not None
    n_first = first["read"]["chunk"]["n_samples"]
    assert first["read"]["next_sequence"] == n_first
    assert first["read"]["first_sequence"] == 0
    assert first["read"]["contiguous"] is True

    second = streaming.read_new(sid, timeout=0.3)
    if second["read"] is not None:
        # only samples appended after the first read — never a replay
        assert second["read"]["first_sequence"] == first["read"]["next_sequence"]
        assert second["read"]["chunk"]["n_samples"] > 0
    streaming.disconnect(sid)


def test_infer_consumes_each_sample_once(fake_adapter, monkeypatch):
    """M1 acceptance core: infer windows see disjoint sample ranges."""
    res = streaming.connect("lsl")
    sid = res["stream_id"]

    seen = []

    def fake_infer(chunk, size, device, **kw):
        seen.append(chunk.timestamps[0] if chunk.timestamps is not None else 0.0)
        return {
            "tokens": np.zeros((1, 3, 8), dtype=np.float32),
            "pooled": np.ones((1, 8), dtype=np.float32),
            "token_dim": 8,
            "device": device,
            "model_size": size,
            "window_duration_s": kw.get("duration") or 8.0,
            "sfreq": chunk.sampling_rate,
            "n_channels": chunk.n_channels,
            "compute_device": "cpu",
            "torch_version": "test",
            "latency": {"total_s": 0.01},
        }

    monkeypatch.setattr("universal_brain_engine.models.stream.infer_chunk", fake_infer)
    streaming.infer(sid, "tiny", "eeg", window_s=0.2, overlap=0.0, max_wait_s=5.0)
    streaming.infer(sid, "tiny", "eeg", window_s=0.2, overlap=0.0, max_wait_s=5.0)
    # successive windows must not share their first timestamp — no replay
    assert len(seen) == 2
    assert seen[1] > seen[0]
    streaming.disconnect(sid)
