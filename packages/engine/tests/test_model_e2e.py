"""Level-2 integration test — real UB checkpoint on a real EEG recording.

PROMPT v1.2 §E. This is *not* part of normal CI: it is opt-in because it
needs the Universal Brain checkpoint weights (downloaded once from Hugging
Face by ``universal_brain.load_encoder``/``load_processor``) and a recorded
EEG file.

Run manually:

    UB_MODEL_E2E=1 uv run pytest tests/test_model_e2e.py -s

Recording selection:

- ``UB_E2E_RECORDING`` — path to any file ``datasets.recordings`` supports
  (EDF/FIF/BDF/VHDR/SET/SNIRF). Use your own or a small public EEG file.
- Otherwise the test downloads one run of the PhysioNet EEG Motor
  Movement/Imagery dataset (ODC-By 1.0, ~25 MB, public domain-ish research
  data) into a temp dir — only on explicit opt-in runs.

What it validates (structural, not predictive — the snippet has no
labels): checkpoint loading, processor+encoder execution, input
compatibility, output shapes/types, provenance metadata, and error
handling for incompatible inputs.
"""

import os
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get("UB_MODEL_E2E") != "1",
    reason="opt-in model integration test — set UB_MODEL_E2E=1 to run",
)

mne = pytest.importorskip("mne")

_EEGMMIDB_URL = "https://physionet.org/files/eegmmidb/1.0.0/S001/S001R01.edf"
_MODEL_SIZE = "xtiny"  # smallest checkpoint — keeps the manual run fast
_CROP_S = 12.0  # > 8 s eeg window so the windower emits one full window


def _recording_path(tmp_path: Path) -> Path:
    env = os.environ.get("UB_E2E_RECORDING")
    if env:
        p = Path(env)
        if not p.is_file():
            pytest.fail(f"UB_E2E_RECORDING does not exist: {p}")
        return p
    dest = tmp_path / "S001R01.edf"
    if not dest.exists():
        import urllib.request

        urllib.request.urlretrieve(_EEGMMIDB_URL, dest)
    return dest


def _eeg_chunk(path: Path, crop_s: float = _CROP_S):
    """Real recorded EEG → StreamChunk on the acquisition time base."""
    from universal_brain_contract import StreamChunk

    raw = mne.io.read_raw_edf(path, preload=True, verbose="error")
    raw.pick("eeg")
    raw.crop(0.0, crop_s)
    sfreq = float(raw.info["sfreq"])
    n = raw.n_times
    ts = np.arange(n) / sfreq
    return StreamChunk(
        data=raw.get_data().astype(np.float32),
        timestamps=ts,
        sampling_rate=sfreq,
        channel_names=list(raw.ch_names),
        channel_types=["eeg"] * len(raw.ch_names),
        units=[None] * len(raw.ch_names),  # EDF unit codes not normalized here
        source_id=f"e2e:{path.name}",
        metadata={"recording": str(path), "crop_s": crop_s},
    ), raw


def test_real_checkpoint_streaming_inference(tmp_path, capsys):
    from universal_brain_engine.models import stream
    from universal_brain_engine.models.inference import _ub_version

    path = _recording_path(tmp_path)
    chunk, raw = _eeg_chunk(path)

    # acquisition → windower: one full 8 s window from the 12 s crop
    w = stream.StreamWindower(window_s=8.0, sfreq=chunk.sampling_rate)
    windows = w.push(chunk)
    assert len(windows) == 1
    win = windows[0]
    assert win.n_samples == round(8.0 * chunk.sampling_rate)
    assert win.channel_names == chunk.channel_names  # order preserved
    assert win.metadata["stream_segment"] == 0

    # real processor + real encoder — no stubs anywhere on this path
    res = stream.infer_chunk(win, _MODEL_SIZE, "eeg")

    tokens = np.asarray(res["tokens"])
    pooled = np.asarray(res["pooled"])
    assert tokens.ndim == 3 and tokens.shape[0] == 1
    assert pooled.ndim == 2 and pooled.shape[0] == 1 and pooled.shape[1] > 0
    assert np.issubdtype(pooled.dtype, np.floating)
    assert np.all(np.isfinite(pooled))
    assert res["window_duration_s"] == pytest.approx(8.0)
    assert res["sfreq"] == pytest.approx(chunk.sampling_rate)
    assert res["n_channels"] == win.n_channels
    assert set(res["latency"]) >= {"total_s", "processor_s", "encoder_s"}
    assert res["latency"]["total_s"] >= 0

    # record model/checkpoint + preprocessing identity in the test output
    with capsys.disabled():
        print(
            "\n[e2e] recording:",
            path.name,
            f"({raw.info['meas_date']}, {win.n_channels} EEG ch @ {win.sampling_rate} Hz)",
        )
        print(
            "[e2e] model:",
            _MODEL_SIZE,
            "eeg",
            "| universal_brain",
            _ub_version(),
            "| window",
            res["window_duration_s"],
            "s",
            "| tokens",
            tuple(tokens.shape),
            "| pooled",
            tuple(pooled.shape),
            "| latency",
            {k: round(v, 3) for k, v in res["latency"].items()},
        )


def test_real_checkpoint_rejects_incompatible_input(tmp_path):
    """Same real path must fail cleanly on an input it cannot encode."""
    from universal_brain_contract import StreamChunk

    from universal_brain_engine.models import stream

    _recording_path(tmp_path)  # ensure recording available (skip path shared)
    short = StreamChunk(
        data=np.zeros((4, 100), dtype=np.float32),
        timestamps=np.arange(100) / 100.0,
        sampling_rate=100.0,
        channel_names=[f"eeg{i}" for i in range(4)],
        channel_types=["eeg"] * 4,
    )
    with pytest.raises(ValueError, match="needs 8.0s"):
        stream.infer_chunk(short, _MODEL_SIZE, "eeg")
