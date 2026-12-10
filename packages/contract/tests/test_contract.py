import numpy as np
import pytest

from universal_brain_contract import Event, StreamChunk


def _chunk(**kw):
    base = {
        "data": np.zeros((4, 100), dtype=np.float32),
        "sampling_rate": 250.0,
        "channel_names": [f"ch{i}" for i in range(4)],
        "channel_types": ["eeg"] * 4,
        "units": ["V"] * 4,
    }
    base.update(kw)
    return StreamChunk(**base)


def test_valid_chunk_passes():
    assert _chunk().validate() == []


def test_properties():
    c = _chunk(timestamps=np.arange(100) / 250.0)
    assert c.n_channels == 4 and c.n_samples == 100
    assert c.duration_s == pytest.approx(0.4)
    assert c.as_array().shape == (4, 100)


def test_wrong_ndim():
    c = _chunk(data=np.zeros(100, dtype=np.float32))
    assert any("2-D" in p for p in c.validate())


def test_empty_data():
    c = _chunk(data=np.zeros((0, 10), dtype=np.float32))
    assert any("empty" in p for p in c.validate())


def test_channel_metadata_length_mismatch():
    c = _chunk(channel_names=["a", "b"])
    assert any("channel_names" in p for p in c.validate())


def test_empty_channel_metadata_is_unknown_not_error():
    c = _chunk(channel_names=[], channel_types=[], units=[])
    assert c.validate() == []


def test_bad_sampling_rate():
    for bad in (0.0, -1.0, np.nan):
        assert any("sampling_rate" in p for p in _chunk(sampling_rate=bad).validate())
    assert _chunk(sampling_rate=None).validate() == []


def test_timestamps_length_and_monotonic():
    c = _chunk(timestamps=np.arange(50) / 250.0)
    assert any("timestamps length" in p for p in c.validate())
    c2 = _chunk(timestamps=np.linspace(0, 1, 100)[::-1])
    assert any("monotonically" in p for p in c2.validate())
    c3 = _chunk(timestamps=np.full(100, np.nan))
    assert any("non-finite" in p for p in c3.validate())


def test_non_finite_data():
    d = np.zeros((4, 100), dtype=np.float32)
    d[0, 5] = np.nan
    assert any("non-finite" in p for p in _chunk(data=d).validate())


def test_event_validation():
    c = _chunk(events=[Event(onset=1.0, duration=-0.5, label="x")])
    assert any("duration" in p for p in c.validate())
    c2 = _chunk(events=[Event(onset=np.nan)])
    assert any("onset" in p for p in c2.validate())


def test_event_offset():
    assert Event(onset=2.0, duration=0.5).offset == 2.5
    assert Event(onset=2.0).duration == 0.0


# ---- RingBuffer ---------------------------------------------------------


def test_ringbuffer_append_and_newest():
    from universal_brain_contract import RingBuffer

    buf = RingBuffer(max_samples=100)
    buf.append(np.ones((2, 30)), np.arange(30.0))
    buf.append(np.zeros((2, 30)) + 2, np.arange(30.0, 60.0))
    data, ts = buf.newest(40)
    assert data.shape == (2, 40)
    assert ts is not None and ts.shape == (40,)
    assert data[0, 0] == pytest.approx(1.0)  # oldest retained sample
    assert data[0, -1] == pytest.approx(2.0)
    assert buf.size == 60
    assert buf.dropped == 0


def test_ringbuffer_newest_non_consuming():
    from universal_brain_contract import RingBuffer

    buf = RingBuffer()
    buf.append(np.ones((1, 10)))
    a, _ = buf.newest(5)
    b, _ = buf.newest(5)
    assert a.shape == b.shape == (1, 5)
    assert buf.size == 10  # nothing consumed


def test_ringbuffer_sample_cap_drops_oldest():
    from universal_brain_contract import RingBuffer

    buf = RingBuffer(max_samples=50)
    buf.append(np.ones((1, 40)))
    buf.append(np.ones((1, 40)))
    assert buf.size == 50
    assert buf.dropped == 30
    data, _ = buf.newest()
    assert data.shape == (1, 50)


def test_ringbuffer_time_eviction():
    from universal_brain_contract import RingBuffer

    buf = RingBuffer(max_seconds=10.0)
    buf.append(np.ones((1, 100)), np.arange(100.0))
    buf.append(np.ones((1, 100)) * 2, np.arange(100.0, 200.0))
    # newest=199, horizon=189 → first chunk gone, second trimmed to ts>=189
    assert buf.dropped == 189
    assert buf.size == 11
    _data, ts = buf.newest()
    assert ts is not None and ts[0] == pytest.approx(189.0)


def test_ringbuffer_chunk_fallback():
    from universal_brain_contract import RingBuffer

    buf = RingBuffer(max_chunks=4)
    for _ in range(10):
        buf.append(np.ones((1, 1)))
    assert buf.n_chunks == 4
    assert buf.dropped == 6


def test_ringbuffer_mismatched_timestamps_dropped():
    from universal_brain_contract import RingBuffer

    buf = RingBuffer()
    buf.append(np.ones((1, 5)), np.arange(3.0))  # wrong length → ignored
    data, ts = buf.newest()
    assert data.shape == (1, 5)
    assert ts is None
