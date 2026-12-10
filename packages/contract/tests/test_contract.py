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


# ---- Cursor / StreamConsumer (Reliable Streaming M1) ---------------------


def test_cursor_no_redelivery():
    from universal_brain_contract import RingBuffer

    buf = RingBuffer()
    buf.append(np.ones((1, 10)))
    cur = buf.new_cursor()
    r1 = cur.read_new()
    assert r1.first_sequence == 0 and r1.next_sequence == 10
    assert r1.contiguous and r1.dropped_samples == 0
    buf.append(np.zeros((1, 5)))
    r2 = cur.read_new()
    assert r2.first_sequence == 10 and r2.next_sequence == 15
    assert cur.read_new() is None  # nothing new


def test_cursors_are_independent():
    from universal_brain_contract import RingBuffer

    buf = RingBuffer()
    buf.append(np.ones((1, 10)))
    a, b = buf.new_cursor(), buf.new_cursor()
    ra = a.read_new()
    assert ra.next_sequence == 10
    rb = b.read_new()  # second consumer still gets the full backlog
    assert rb.first_sequence == 0 and rb.next_sequence == 10


def test_cursor_reports_overflow_gap():
    from universal_brain_contract import RingBuffer

    # cursor survives eviction → contiguous read from its position
    buf = RingBuffer(max_samples=25)
    buf.append(np.ones((1, 10)))  # seq 0..9
    cur = buf.new_cursor()
    assert cur.read_new().next_sequence == 10
    buf.append(np.zeros((1, 20)))  # seq 10..29; oldest retained becomes 5
    r = cur.read_new()
    assert r.first_sequence == 10 and r.next_sequence == 30
    assert r.contiguous and r.dropped_samples == 0
    assert r.data.shape == (1, 20)

    # a cursor bound before eviction reports the gap honestly
    buf2 = RingBuffer(max_samples=10)
    buf2.append(np.ones((1, 10)))  # seq 0..9
    cur2 = buf2.new_cursor()
    cur2.read_new()  # binds cursor at next_sequence=10
    buf2.append(np.zeros((1, 20)))  # seq 10..29; buffer keeps only 20..29
    r2 = cur2.read_new()
    assert r2.dropped_samples == 10
    assert r2.contiguous is False
    assert r2.first_sequence == 20  # starts at oldest retained, gap reported


def test_cursor_n_samples_limits_read():
    from universal_brain_contract import RingBuffer

    buf = RingBuffer()
    buf.append(np.ones((1, 10)))
    cur = buf.new_cursor()
    r = cur.read_new(4)
    assert r.data.shape == (1, 4)
    assert r.next_sequence == 4
    r2 = cur.read_new(4)
    assert r2.first_sequence == 4


def test_cursor_clear_raises_reset():
    from universal_brain_contract import RingBuffer, StreamResetError

    buf = RingBuffer()
    buf.append(np.ones((1, 5)))
    cur = buf.new_cursor()
    cur.read_new()
    buf.clear()
    buf.append(np.zeros((1, 5)))
    with pytest.raises(StreamResetError):
        cur.read_new()


def test_cursor_read_carries_timestamps():
    from universal_brain_contract import RingBuffer

    buf = RingBuffer()
    buf.append(np.ones((1, 5)), np.arange(5.0))
    buf.append(np.ones((1, 5)) * 2, np.arange(5.0, 10.0))
    r = buf.new_cursor().read_new()
    assert r.data.shape == (1, 10)
    assert r.timestamps is not None
    assert r.timestamps[-1] == pytest.approx(9.0)
    assert r.first_sequence == 0 and r.next_sequence == 10


def test_stream_consumer_wraps_reads():
    from universal_brain_contract import RingBuffer, StreamRead
    from universal_brain_contract.consumer import StreamConsumer

    buf = RingBuffer()
    buf.append(np.ones((2, 8)))
    meta = {
        "sampling_rate": 100.0,
        "channel_names": ["a", "b"],
        "channel_types": ["eeg", "eeg"],
        "units": ["V", "V"],
        "events": [],
        "source_id": "test",
        "metadata": {"k": "v"},
    }
    consumer = StreamConsumer(buffer_fn=lambda: buf, meta_fn=lambda: meta)
    read = consumer.read_new(timeout=0.2)
    assert isinstance(read, StreamRead)
    assert read.chunk.n_samples == 8
    assert read.chunk.sampling_rate == 100.0
    assert read.chunk.source_id == "test"
    assert read.chunk.metadata == {"k": "v"}
    assert read.next_sequence == 8
    assert consumer.next_sequence == 8
    assert consumer.read_new(timeout=0.05) is None  # caught up


def test_stream_consumer_reset_on_new_buffer():
    from universal_brain_contract import RingBuffer, StreamResetError
    from universal_brain_contract.consumer import StreamConsumer

    buf = RingBuffer()
    buf.append(np.ones((1, 5)))
    current = {"buf": buf}
    consumer = StreamConsumer(buffer_fn=lambda: current["buf"], meta_fn=dict)
    consumer.read_new(timeout=0.2)
    # simulate source restart: a *different* buffer object
    current["buf"] = RingBuffer()
    current["buf"].append(np.zeros((1, 5)))
    with pytest.raises(StreamResetError, match="restarted"):
        consumer.read_new(timeout=0.2)


# ---- §5: hard capacity under mixed timestamp availability ------------------


def test_hard_sample_cap_with_timestamps():
    """max_samples binds even when max_seconds would retain more."""
    from universal_brain_contract import RingBuffer

    buf = RingBuffer(max_seconds=3600.0, max_samples=50)
    for i in range(10):
        buf.append(np.ones((1, 20)), np.arange(i * 20.0, (i + 1) * 20.0))
    assert buf.size == 50
    assert buf.dropped == 150


def test_untimed_chunks_do_not_bypass_caps():
    """Untimed head chunks used to block time eviction entirely; the hard
    caps must still bound the buffer when the newest chunk is timed."""
    from universal_brain_contract import RingBuffer

    buf = RingBuffer(max_seconds=1000.0, max_samples=60)
    for _ in range(5):
        buf.append(np.ones((1, 20)))  # untimed
    for i in range(5):
        buf.append(np.ones((1, 20)), np.arange(i * 20.0, (i + 1) * 20.0))
    assert buf.size <= 60
    assert buf.dropped >= 40


def test_timed_then_untimed_alternating():
    from universal_brain_contract import RingBuffer

    buf = RingBuffer(max_samples=30)
    for i in range(6):
        ts = np.arange(i * 10.0, (i + 1) * 10.0) if i % 2 == 0 else None
        buf.append(np.ones((1, 10)), ts)
    assert buf.size <= 30


def test_oversized_single_chunk_trimmed_to_cap():
    from universal_brain_contract import RingBuffer

    buf = RingBuffer(max_samples=25)
    buf.append(np.ones((1, 100)))
    assert buf.size == 25
    assert buf.dropped == 75
    data, _ = buf.newest()
    assert data.shape == (1, 25)


def test_cursor_detects_eviction_under_mixed_timestamps():
    """Every consumer sees the loss: contiguous=False + dropped count."""
    from universal_brain_contract import RingBuffer

    buf = RingBuffer(max_samples=40)
    buf.append(np.ones((1, 20)))
    cur = buf.new_cursor()
    first = cur.read_new()
    assert first is not None
    # overflow the buffer, then read again
    for i in range(6):
        buf.append(np.ones((1, 20)))
    read = cur.read_new()
    assert read is not None
    assert read.dropped_samples > 0 or not read.contiguous
