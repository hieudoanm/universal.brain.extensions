"""§7.3 tier-1 modality tests: reader + contract level only.

Each modality gets a small synthetic recording; we verify inspection,
modality classification, and the fields downstream stages rely on. Model
execution is intentionally not exercised here (needs real checkpoints) —
processor/encoder integration is covered by the stubbed tests in
test_models.py / test_stream.py.
"""

import numpy as np
import pytest

mne = pytest.importorskip("mne")

from universal_brain_engine.datasets import recordings


def _raw(ch_types, sfreq=200.0, n_times=400, seed=0):
    rng = np.random.default_rng(seed)
    data = rng.normal(size=(len(ch_types), n_times)).astype(np.float32)
    info = mne.create_info([f"ch{i}" for i in range(len(ch_types))], sfreq, ch_types)
    return mne.io.RawArray(data, info)


@pytest.mark.parametrize(
    "ch_types,expected",
    [
        (["eeg"] * 4, "eeg"),
        (["seeg"] * 4, "ieeg"),
        (["ecog"] * 4, "ieeg"),
        (["mag", "grad"] * 2, "meg"),
        (["hbo", "hbr"] * 2, "fnirs"),
    ],
)
def test_modality_classification_fif(tmp_path, ch_types, expected):
    p = tmp_path / "rec_raw.fif"
    _raw(ch_types).save(str(p), overwrite=True)
    assert recordings.modality_of(p) == expected
    info = recordings.inspect(str(p))
    assert info["sfreq"] == pytest.approx(200.0)
    assert info["n_channels"] == len(ch_types)
    assert info["duration_s"] == pytest.approx(2.0)


def _write_minimal_edf(path, n_signals=4, n_samples=256, sfreq=256.0):
    """Write a tiny valid EDF (no edfio dependency needed to *read* one).

    Layout: 256-byte fixed header + 256-byte per-signal header, then
    little-endian int16 samples, one 1-second data record.
    """
    record_s = 1.0
    samples_per_record = int(sfreq * record_s)
    n_records = max(1, n_samples // samples_per_record)
    nsig = n_signals

    def field(value, width):
        s = str(value)
        assert len(s) <= width, (value, width)
        return s.ljust(width).encode("ascii")

    header_bytes = 256 + nsig * 256
    hdr = b""
    hdr += field("0", 8)  # version
    hdr += field("UBX", 80)  # patient
    hdr += field("synthetic", 80)  # recording
    hdr += field("01.01.24", 8)  # start date dd.mm.yy
    hdr += field("00.00.00", 8)  # start time
    hdr += field(header_bytes, 8)
    hdr += field("", 44)  # reserved
    hdr += field(n_records, 8)  # data records
    hdr += field(record_s, 8)  # record duration s
    hdr += field(nsig, 4)

    # EDF signal headers are column-major: every signal's label, then every
    # transducer, then every physical dimension, and so on.
    cols = [
        [(f"EEG{i:02d}", 16) for i in range(nsig)],  # label
        [("", 80) for _ in range(nsig)],  # transducer
        [("uV", 8) for _ in range(nsig)],  # phys dim
        [(-500, 8) for _ in range(nsig)],  # phys min
        [(500, 8) for _ in range(nsig)],  # phys max
        [(-32768, 8) for _ in range(nsig)],  # dig min
        [(32767, 8) for _ in range(nsig)],  # dig max
        [("", 80) for _ in range(nsig)],  # prefilter
        [(samples_per_record, 8) for _ in range(nsig)],
        [("", 32) for _ in range(nsig)],  # reserved
    ]
    for col in cols:
        for value, width in col:
            hdr += field(value, width)

    assert len(hdr) == header_bytes
    rng = np.random.default_rng(0)
    scale = 100.0  # uV per digital unit-ish
    records = []
    for _ in range(n_records):
        for i in range(nsig):
            sig = rng.normal(0, scale, samples_per_record)
            dig = np.clip(sig / 500.0 * 32767, -32768, 32767).astype("<i2")
            records.append(dig.tobytes())
    path.write_bytes(hdr + b"".join(records))


def test_modality_classification_edf(tmp_path):
    """EEG in EDF — the most common clinical export format."""
    p = tmp_path / "rec.edf"
    _write_minimal_edf(p)
    assert p.suffix == ".edf"
    assert recordings.modality_of(p) == "eeg"
    info = recordings.inspect(str(p))
    assert info["format"] == "edf"
    assert info["n_channels"] == 4
    assert info["sfreq"] == pytest.approx(256.0)


def test_mixed_channel_types_pick_first_modality(tmp_path):
    """A file with EEG+EOG still classifies as eeg (eog isn't a UB modality)."""
    p = tmp_path / "mixed_raw.fif"
    _raw(["eeg", "eeg", "eog"]).save(str(p), overwrite=True)
    assert recordings.modality_of(p) == "eeg"


def test_unsupported_extension_unknown_modality(tmp_path):
    p = tmp_path / "data.csv"
    p.write_text("1,2,3")
    assert recordings.modality_of(p) is None
