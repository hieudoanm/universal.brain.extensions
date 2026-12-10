"""StreamWindower + infer_chunk — online inference path (PROMPT §6)."""

import numpy as np
import pytest
from universal_brain_contract import StreamChunk

from universal_brain_engine.models import stream
from universal_brain_engine.models.inference import _encoders, _processors

mne = pytest.importorskip("mne")


def _chunk(n_samples=100, sfreq=100.0, ch=2, t0=0.0):
    ts = t0 + np.arange(n_samples) / sfreq
    return StreamChunk(
        data=np.random.default_rng(0).normal(size=(ch, n_samples)).astype(np.float32),
        timestamps=ts,
        sampling_rate=sfreq,
        channel_names=[f"ch{i}" for i in range(ch)],
        channel_types=["eeg"] * ch,
        units=["V"] * ch,
        source_id="test",
    )


# ---- StreamWindower -----------------------------------------------------


def test_windower_emits_fixed_windows():
    w = stream.StreamWindower(window_s=1.0, sfreq=100.0, mode="samples")
    out = w.push(_chunk(100))  # exactly one 1 s window
    assert len(out) == 1
    assert out[0].n_samples == 100
    assert out[0].sampling_rate == 100.0
    assert w.emitted_windows == 1


def test_windower_holds_incomplete_window():
    w = stream.StreamWindower(window_s=1.0, sfreq=100.0, mode="samples")
    assert w.push(_chunk(50)) == []
    assert w.buffered_samples == 50
    out = w.push(_chunk(60))
    assert len(out) == 1 and out[0].n_samples == 100
    assert w.buffered_samples == 10


def test_windower_overlap_hop():
    w = stream.StreamWindower(window_s=1.0, sfreq=100.0, overlap=0.5, mode="samples")
    # 150 samples, window 100 / hop 50 → windows starting at 0 and 50
    out1 = w.push(_chunk(150))
    assert len(out1) == 2
    out2 = w.push(_chunk(100))
    assert len(out2) == 2
    assert w.emitted_windows == 4


def test_windower_rejects_invalid_chunk():
    w = stream.StreamWindower(window_s=1.0, sfreq=100.0)
    bad = StreamChunk(data=np.zeros((2, 3, 4), dtype=np.float32))
    with pytest.raises(ValueError, match="invalid StreamChunk"):
        w.push(bad)


def test_windower_buffer_bounded():
    w = stream.StreamWindower(
        window_s=60.0, sfreq=100.0, max_buffer_s=2.0, mode="samples"
    )
    for _ in range(10):
        w.push(_chunk(100))
    assert w.buffered_samples <= 200
    assert w.dropped_samples > 0


# ---- infer_chunk ---------------------------------------------------------


def test_infer_chunk_rejects_file_only_modalities():
    chunk = _chunk(1600, sfreq=200.0)
    for device in ("fmri", "fnirs"):
        with pytest.raises(ValueError, match="file input"):
            stream.infer_chunk(chunk, "tiny", device)


def test_infer_chunk_validates_inputs():
    chunk = _chunk(100, sfreq=100.0)
    with pytest.raises(ValueError, match="unknown model size"):
        stream.infer_chunk(chunk, "huge", "eeg")
    with pytest.raises(ValueError, match="unknown device"):
        stream.infer_chunk(chunk, "tiny", "eeg-ish")
    with pytest.raises(ValueError, match="too short|needs"):
        stream.infer_chunk(chunk, "tiny", "eeg")  # 1 s < 8 s eeg window


def test_infer_chunk_rejects_invalid_chunk():
    bad = StreamChunk(data=np.zeros((0, 10), dtype=np.float32), sampling_rate=100.0)
    with pytest.raises(ValueError, match="invalid StreamChunk"):
        stream.infer_chunk(bad, "tiny", "eeg")


def _stub(size="tiny", device="eeg", tokens=None):
    import torch

    class P:
        device = torch.device("cpu")

    class Enc:
        def parameters(self):
            return iter([P()])

        def __call__(self, **_):
            return tokens if tokens is not None else torch.zeros(1, 4, 8)

    _processors[(size, device)] = lambda *a, **kw: {"x": kw.get("starts")}
    _encoders[(size, device)] = Enc()


def test_infer_chunk_runs_and_reports_latency():
    _stub()
    chunk = _chunk(1700, sfreq=200.0)  # >8 s @200 Hz → last 1600 used
    res = stream.infer_chunk(chunk, "tiny", "eeg")
    assert res["tokens"].shape == (1, 4, 8)
    assert res["pooled"].shape == (1, 8)
    assert res["window_duration_s"] == 8.0
    assert res["sfreq"] == 200.0
    assert set(res["latency"]) >= {"total_s", "processor_s", "encoder_s"}
    assert res["latency"]["total_s"] >= 0


def test_infer_chunk_explicit_duration():
    _stub()
    chunk = _chunk(600, sfreq=100.0)  # 6 s
    res = stream.infer_chunk(chunk, "tiny", "eeg", duration=4.0)
    assert res["window_duration_s"] == 4.0


def test_chunk_to_raw_metadata():
    chunk = _chunk(50, sfreq=250.0, ch=3)
    raw = stream._chunk_to_raw(chunk)
    assert raw.info["sfreq"] == 250.0
    assert raw.ch_names == ["ch0", "ch1", "ch2"]
    assert raw.get_channel_types() == ["eeg"] * 3
    assert raw.n_times == 50


def test_simulated_stream_to_inference():
    """§6 acceptance: LSL-style chunks → windower → UB tokens, end to end."""
    _stub()
    w = stream.StreamWindower(window_s=8.0, sfreq=200.0)
    results = []
    t = 0.0
    # simulate ~10 s of 200 Hz EEG in 1 s chunks (200 samples each)
    for _ in range(10):
        chunk = _chunk(200, sfreq=200.0, t0=t)
        t += 1.0
        for win in w.push(chunk):
            results.append(stream.infer_chunk(win, "tiny", "eeg"))
    assert len(results) == 1  # 10 s → one full 8 s window + 2 s remainder
    r = results[0]
    assert r["tokens"].shape[0] == 1
    assert r["window_duration_s"] == 8.0
    assert r["latency"]["total_s"] >= 0
    assert w.emitted_windows == 1


# ---- M2: timestamp-aware windowing ---------------------------------------


def _timed_chunk(ts, sfreq=200.0, ch=1):
    ts = np.asarray(ts, dtype=np.float64)
    return StreamChunk(
        data=np.zeros((ch, ts.size), dtype=np.float32),
        timestamps=ts,
        sampling_rate=sfreq,
    )


def _regular_ts(n, sfreq=200.0, t0=0.0):
    return t0 + np.arange(n) / sfreq


def test_timestamp_mode_regular_stream():
    w = stream.StreamWindower(window_s=2.0, sfreq=200.0)  # auto → timestamps
    ts = _regular_ts(2000)  # 10 s @ 200 Hz
    out = w.push(_timed_chunk(ts))
    assert w.resolved_mode == "timestamps"
    assert len(out) == 5  # [0,2) [2,4) [4,6) [6,8) [8,10)
    assert all(win.n_samples == 400 for win in out)
    assert out[0].timestamps[0] == pytest.approx(0.0)
    assert out[-1].timestamps[-1] == pytest.approx(9.995)
    assert w.rejected_windows == 0


def test_timestamp_mode_missing_sample_rejects_window():
    ts = _regular_ts(2000)
    ts = np.delete(ts, 500)  # one missing 200 Hz sample at t=2.5
    w = stream.StreamWindower(window_s=2.0, sfreq=200.0, gap_policy="reject")
    out = w.push(_timed_chunk(ts))
    # windows [0,2) [4,6) [6,8) [8,10) clean; [2,4) contains the gap
    assert len(out) == 4
    assert w.rejected_windows == 1
    assert w.timing_anomalies["gap"] >= 1


def test_timestamp_mode_100ms_interruption():
    ts = np.concatenate([_regular_ts(1000), _regular_ts(1000, t0=5.1)])
    w = stream.StreamWindower(window_s=2.0, sfreq=200.0)
    out = w.push(_timed_chunk(ts))
    starts = [float(win.timestamps[0]) for win in out]
    # gap at t=5.0→5.1 kills the [4,6) window; later windows resume
    assert 4.0 not in starts
    assert w.rejected_windows >= 1
    assert w.timing_anomalies["gap"] >= 1


def test_timestamp_mode_duplicate_timestamps():
    ts = _regular_ts(2000)
    ts[100] = ts[99]  # duplicate
    w = stream.StreamWindower(window_s=2.0, sfreq=200.0)
    out = w.push(_timed_chunk(ts))
    assert w.timing_anomalies["duplicate"] >= 1
    assert w.rejected_windows >= 1  # the [0,2) window contains it
    assert len(out) == 4


def test_timestamp_mode_out_of_order_repaired_and_counted():
    # out-of-order can only arrive across chunks — the contract rejects
    # non-monotonic timestamps within a single StreamChunk
    w = stream.StreamWindower(window_s=2.0, sfreq=200.0)
    out = w.push(_timed_chunk(_regular_ts(1000)))  # t = 0..4.995
    out += w.push(_timed_chunk(_regular_ts(1000, t0=4.9925)))  # overlaps backward
    assert w.timing_anomalies["out_of_order"] >= 1
    # sorting repairs order → windows still emitted, monotonic ts
    # (coverage ends at ~9.99 s → 4 complete 2 s windows)
    assert len(out) == 4
    for win in out:
        assert np.all(np.diff(win.timestamps) >= 0)


def test_timestamp_mode_clock_reset():
    # a clock reset can only arrive across chunks (contract rejects
    # non-monotonic timestamps within one StreamChunk)
    w = stream.StreamWindower(window_s=2.0, sfreq=200.0)
    w.push(_timed_chunk(_regular_ts(1000)))  # t = 0..4.995
    w.push(_timed_chunk(_regular_ts(1000, t0=3.0)))  # jumps back ~2 s
    assert w.timing_anomalies["clock_reset"] >= 1


def test_timestamp_mode_rate_drift_detected():
    # first half at 200 Hz, second half at 100 Hz (dt=10 ms)
    ts = np.concatenate([_regular_ts(1000, 200.0), 5.0 + _regular_ts(500, 100.0)])
    w = stream.StreamWindower(window_s=2.0, sfreq=200.0)
    w.push(_timed_chunk(ts))
    # windows in the 100 Hz region imply ~100 Hz → rate_change counted
    assert w.timing_anomalies["rate_change"] >= 1


def test_timestamp_mode_allow_policy_emits_gap_windows():
    ts = np.concatenate([_regular_ts(1000), _regular_ts(1000, t0=5.1)])
    w = stream.StreamWindower(window_s=2.0, sfreq=200.0, gap_policy="allow")
    out = w.push(_timed_chunk(ts))
    assert len(out) == 5  # every window emitted despite the gap
    assert w.rejected_windows == 0
    assert w.timing_anomalies["gap"] >= 1  # still detected, honestly


def test_timestamp_mode_requires_timestamps():
    w = stream.StreamWindower(window_s=1.0, sfreq=100.0, mode="timestamps")
    bare = StreamChunk(data=np.zeros((1, 100), dtype=np.float32), sampling_rate=100.0)
    with pytest.raises(ValueError, match="requires chunks with timestamps"):
        w.push(bare)


def test_sample_mode_ignores_timing():
    w = stream.StreamWindower(window_s=1.0, sfreq=100.0, mode="samples")
    out = w.push(_chunk(150))  # timestamps present but mode is samples
    assert w.resolved_mode == "samples"
    assert len(out) == 1 and out[0].n_samples == 100


# ---- M3: metadata + events propagation ------------------------------------


def test_windower_preserves_metadata_and_events():
    from universal_brain_contract import Event

    ts = _regular_ts(400)  # 2 s @ 200 Hz
    chunk = StreamChunk(
        data=np.zeros((2, 400), dtype=np.float32),
        timestamps=ts,
        sampling_rate=200.0,
        channel_names=["Fp1", "Fp2"],
        channel_types=["eeg", "eog"],
        units=["V", "V"],
        events=[
            Event(onset=0.5, duration=0.1, label="inside"),
            Event(onset=1.0, duration=0.0, label="boundary"),  # w1 left edge
            Event(onset=0.5, duration=2.0, label="spanning"),  # crosses windows
        ],
        source_id="src-1",
        subject_id="sub-01",
        session_id="ses-07",
        metadata={"device": "cyton", "gain": 24},
    )
    w = stream.StreamWindower(window_s=1.0, sfreq=200.0, overlap=0.0)
    out = w.push(chunk)
    assert len(out) == 2
    w0, w1 = out
    # metadata survives windowing
    for win in (w0, w1):
        assert win.channel_names == ["Fp1", "Fp2"]
        assert win.channel_types == ["eeg", "eog"]
        assert win.units == ["V", "V"]
        assert win.source_id == "src-1"
        assert win.subject_id == "sub-01"
        assert win.session_id == "ses-07"
        # §8 provenance keys are added on top of the source metadata
        assert win.metadata["device"] == "cyton"
        assert win.metadata["gain"] == 24
        assert win.metadata["stream_segment"] == 0
    # event assignment: inside→w0 only; boundary@2.0 → w1 only (half-open);
    # spanning [1.0,3.0) overlaps both windows
    assert [e.label for e in w0.events] == ["inside", "spanning"]
    assert [e.label for e in w1.events] == ["boundary", "spanning"]
    # original stream-clock onsets retained
    assert w0.events[0].onset == pytest.approx(0.5)


# ---- §2/§3/§6: segments, clock epochs, metadata consistency --------------


def test_reset_pending_discards_only_incomplete():
    w = stream.StreamWindower(window_s=2.0, sfreq=200.0, mode="samples")
    w.push(_chunk(600))  # emits 1 window (400), 200 pending
    assert w.buffered_samples == 200
    n = w.reset_pending()
    assert n == 200
    assert w.buffered_samples == 0
    assert w.discarded_pending_samples == 200
    assert w.segment == 0  # same segment unless asked
    w.reset_pending(bump_segment=True)
    assert w.segment == 1


def test_clock_reset_to_zero_new_epoch():
    w = stream.StreamWindower(window_s=2.0, sfreq=200.0)
    out1 = w.push(_timed_chunk(_regular_ts(1000)))  # t = 0..5 s
    n1 = len(out1)
    assert n1 >= 1
    # clock restarts at 0 — a genuine epoch boundary, not reordering
    out2 = w.push(_timed_chunk(_regular_ts(1000, t0=0.0)))
    assert w.timing_anomalies["clock_reset"] >= 1
    assert w.segment == 1
    # pre-reset incomplete pending was discarded, new epoch windows carry
    # the new segment id and never mix with old-epoch samples
    assert w.discarded_pending_samples > 0
    assert all(win.metadata["stream_segment"] == 1 for win in out2)
    assert all(win.metadata["stream_segment"] == 0 for win in out1)


def test_clock_reset_to_different_positive():
    w = stream.StreamWindower(window_s=2.0, sfreq=200.0)
    w.push(_timed_chunk(_regular_ts(1000, t0=10.0)))  # epoch at t≈10..15
    out = w.push(_timed_chunk(_regular_ts(1000, t0=5.0)))  # resets to ~5
    assert w.timing_anomalies["clock_reset"] >= 1
    assert w.segment == 1
    assert all(win.metadata["stream_segment"] == 1 for win in out)


def test_reset_immediately_after_completed_window():
    w = stream.StreamWindower(window_s=2.0, sfreq=200.0)
    w.push(_timed_chunk(_regular_ts(800)))  # exactly 4 s → 2 windows, ~0 pending
    w.push(_timed_chunk(_regular_ts(400, t0=0.0)))  # reset to zero
    assert w.segment == 1
    # whatever was pending is gone; stream continues normally
    out = w.push(_timed_chunk(_regular_ts(800, t0=4.0)))
    assert len(out) >= 1
    assert all(win.metadata["stream_segment"] == 1 for win in out)


def test_minor_out_of_order_within_tolerance_single_epoch():
    w = stream.StreamWindower(window_s=2.0, sfreq=200.0, reorder_tolerance_s=0.25)
    w.push(_timed_chunk(_regular_ts(1000)))  # 0..5 s
    out = w.push(_timed_chunk(_regular_ts(1000, t0=4.9)))  # −0.095 s back
    assert w.timing_anomalies["out_of_order"] >= 1
    assert w.timing_anomalies["clock_reset"] == 0
    assert w.segment == 0  # recoverable reorder, not an epoch
    for win in out:
        assert np.all(np.diff(win.timestamps) >= 0)


def test_out_of_order_beyond_tolerance_is_reset():
    w = stream.StreamWindower(window_s=2.0, sfreq=200.0, reorder_tolerance_s=0.01)
    w.push(_timed_chunk(_regular_ts(1000)))
    out = w.push(_timed_chunk(_regular_ts(1000, t0=4.9)))  # −0.095 s > tol
    assert w.timing_anomalies["clock_reset"] >= 1
    assert w.segment == 1
    assert all(win.metadata["stream_segment"] == 1 for win in out)


def test_metadata_channel_rename_new_segment():
    w = stream.StreamWindower(window_s=1.0, sfreq=100.0, mode="samples")
    c1 = StreamChunk(
        data=np.zeros((3, 150), dtype=np.float32),
        sampling_rate=100.0,
        channel_names=["Cz", "Pz", "Fz"],
        channel_types=["eeg"] * 3,
        units=["V"] * 3,
    )
    w.push(c1)
    c2 = StreamChunk(
        data=np.zeros((3, 150), dtype=np.float32),
        sampling_rate=100.0,
        channel_names=["Cz", "Pz", "Oz"],  # Fz → Oz: same shape, new meaning
        channel_types=["eeg"] * 3,
        units=["V"] * 3,
    )
    out = w.push(c2)
    assert w.metadata_changes == 1
    assert w.segment == 1
    # every emitted window is labelled by exactly one segment's metadata
    assert all(win.metadata["stream_segment"] in (0, 1) for win in out)
    renamed = [win for win in out if win.metadata["stream_segment"] == 1]
    assert renamed and all(win.channel_names == ["Cz", "Pz", "Oz"] for win in renamed)


def test_metadata_units_and_rate_change_detected():
    w = stream.StreamWindower(window_s=1.0, sfreq=100.0, mode="samples")
    base = {
        "sampling_rate": 100.0,
        "channel_names": ["a", "b"],
        "channel_types": ["eeg", "eeg"],
        "units": ["V", "V"],
    }
    w.push(StreamChunk(data=np.zeros((2, 150), dtype=np.float32), **base))
    # units change
    w.push(
        StreamChunk(
            data=np.zeros((2, 150), dtype=np.float32),
            **{**base, "units": ["V", "uV"]},
        )
    )
    assert w.metadata_changes == 1
    # sampling-rate change (>1%)
    w.push(
        StreamChunk(
            data=np.zeros((2, 150), dtype=np.float32),
            **{**base, "sampling_rate": 150.0},
        )
    )
    assert w.metadata_changes == 2
    assert w.segment == 2


def test_metadata_enrichment_not_a_break():
    """unknown → known metadata adopts labels without a segment break."""
    w = stream.StreamWindower(window_s=1.0, sfreq=100.0, mode="samples")
    w.push(StreamChunk(data=np.zeros((2, 150), dtype=np.float32)))
    w.push(
        StreamChunk(
            data=np.zeros((2, 150), dtype=np.float32),
            sampling_rate=100.0,
            channel_names=["a", "b"],
            channel_types=["eeg", "eeg"],
            units=["V", "V"],
        )
    )
    assert w.metadata_changes == 0
    assert w.segment == 0


def test_timestamp_mode_large_gap_emits_no_partial_windows():
    # multi-second hole: windows overlapping it are rejected and no
    # shortened window may be emitted for the half-covered spans (§2/§3)
    w = stream.StreamWindower(window_s=2.0, sfreq=200.0, overlap=0.5)
    out = w.push(_timed_chunk(_regular_ts(400, t0=0.0)))  # 0..2 s
    out += w.push(_timed_chunk(_regular_ts(400, t0=7.0)))  # 7..9 s
    out += w.push(_timed_chunk(_regular_ts(400, t0=9.0)))  # 9..11 s
    assert all(win.n_samples == 400 for win in out)
    starts = [float(win.timestamps[0]) for win in out]
    assert starts == [0.0, 7.0, 8.0, 9.0]  # no dup, no partial, no bridging
    assert w.rejected_windows >= 1
    assert w.timing_anomalies["gap"] >= 1


def test_samples_mode_sequence_gap_discards_pending():
    # timestamp-free chunks (BrainFlow path): a reported sequence gap must
    # never produce a window spanning both sides (§2 acceptance)
    w = stream.StreamWindower(window_s=1.0, sfreq=100.0, mode="samples")

    def chunk(n, fs):
        return StreamChunk(
            data=np.zeros((1, n), dtype=np.float32),
            sampling_rate=100.0,
            channel_names=["c"],
            first_sequence=fs,
            next_sequence=fs + n,
        )

    out = w.push(chunk(150, 0))  # fills 1 window + 50 pending
    assert len(out) == 1
    seg0 = w.segment
    out = w.push(chunk(150, 1000))  # seq jumps 150 -> 1000
    assert w.timing_anomalies["sequence_gap"] == 1
    assert w.segment == seg0 + 1
    assert w.discarded_pending_samples == 50
    # any window emitted is entirely post-gap — none may span the hole
    assert all(x.metadata["seq_min"] >= 1000 for x in out)
    out = w.push(chunk(150, 1150))
    assert len(out) >= 1
    assert all(x.n_samples == 100 for x in out)
    assert all(x.metadata["stream_segment"] == w.segment for x in out)
    assert all(x.metadata["seq_min"] >= 1000 for x in out)


def test_metadata_reorder_and_type_change_are_breaks():
    """§6 — same shape, different semantics: reorder and type changes too."""
    w = stream.StreamWindower(window_s=1.0, sfreq=100.0, mode="samples")
    base = {
        "sampling_rate": 100.0,
        "channel_names": ["a", "b"],
        "channel_types": ["eeg", "eeg"],
        "units": ["V", "V"],
    }
    w.push(StreamChunk(data=np.zeros((2, 150), dtype=np.float32), **base))
    # reordered channels — identical names/shape, different assignment
    w.push(
        StreamChunk(
            data=np.zeros((2, 150), dtype=np.float32),
            **{**base, "channel_names": ["b", "a"]},
        )
    )
    assert w.metadata_changes == 1
    # channel type change on the same names
    w.push(
        StreamChunk(
            data=np.zeros((2, 150), dtype=np.float32),
            **{**base, "channel_types": ["eeg", "emg"]},
        )
    )
    assert w.metadata_changes == 2
    assert w.segment == 2
