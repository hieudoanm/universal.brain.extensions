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
    w = stream.StreamWindower(window_s=1.0, sfreq=100.0)
    out = w.push(_chunk(100))  # exactly one 1 s window
    assert len(out) == 1
    assert out[0].n_samples == 100
    assert out[0].sampling_rate == 100.0
    assert w.emitted_windows == 1


def test_windower_holds_incomplete_window():
    w = stream.StreamWindower(window_s=1.0, sfreq=100.0)
    assert w.push(_chunk(50)) == []
    assert w.buffered_samples == 50
    out = w.push(_chunk(60))
    assert len(out) == 1 and out[0].n_samples == 100
    assert w.buffered_samples == 10


def test_windower_overlap_hop():
    w = stream.StreamWindower(window_s=1.0, sfreq=100.0, overlap=0.5)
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
    w = stream.StreamWindower(window_s=60.0, sfreq=100.0, max_buffer_s=2.0)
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
