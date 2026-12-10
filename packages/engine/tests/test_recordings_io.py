import json

import numpy as np
import pytest

from universal_brain_engine.datasets import recordings

mne = pytest.importorskip("mne")


@pytest.fixture()
def sample_fif(tmp_path):
    sf = 100.0
    t = np.arange(int(2 * sf)) / sf
    info = mne.create_info(["EEG001", "EEG002"], sf, "eeg")
    raw = mne.io.RawArray(
        np.random.default_rng(0).normal(size=(2, len(t))) * 1e-6, info
    )
    p = tmp_path / "test_raw.fif"
    raw.save(p, overwrite=True)
    return p


def test_list_recordings_finds_supported_only(tmp_path, sample_fif):
    rec_dir = tmp_path / "recordings"
    rec_dir.mkdir()
    listed = rec_dir / sample_fif.name
    listed.write_bytes(sample_fif.read_bytes())
    (tmp_path / "datasets").mkdir()
    (tmp_path / "datasets" / "noise.txt").write_text("x")
    (tmp_path / "datasets" / "other.fif").write_bytes(b"junk")

    out = recordings.list_recordings(str(tmp_path))
    paths = {r["path"] for r in out}
    assert str(listed) in paths
    assert str(tmp_path / "datasets" / "other.fif") in paths
    assert not any("noise.txt" in p for p in paths)
    entry = next(r for r in out if r["path"] == str(listed))
    assert entry["format"] == "fif"
    assert entry["relative"].endswith("test_raw.fif")
    assert entry["size_bytes"] > 0


def test_list_recordings_missing_dirs(tmp_path):
    assert recordings.list_recordings(str(tmp_path)) == []


def test_import_file_copies_and_indexes(tmp_path, sample_fif):
    src = tmp_path / "incoming.fif"
    src.write_bytes(sample_fif.read_bytes())
    proj = tmp_path / "proj"
    proj.mkdir()

    entry = recordings.import_file(str(proj), str(src))
    assert entry["name"] == "incoming.fif"
    assert entry["format"] == "fif"
    assert entry["imported_from"] == str(src)
    dest = proj / "recordings" / "incoming.fif"
    assert dest.exists()

    index = json.loads((proj / "recordings" / "index.json").read_text())
    assert index["recordings"][-1]["path"] == str(dest)

    # re-import same name → deduplicated filename, index updated not duplicated
    entry2 = recordings.import_file(str(proj), str(src))
    assert entry2["name"] == "incoming_1.fif"
    index = json.loads((proj / "recordings" / "index.json").read_text())
    assert len(index["recordings"]) == 2


def test_import_file_rejects(tmp_path):
    with pytest.raises(FileNotFoundError):
        recordings.import_file(str(tmp_path), str(tmp_path / "nope.fif"))
    bad = tmp_path / "x.txt"
    bad.write_text("hi")
    with pytest.raises(ValueError, match="unsupported format"):
        recordings.import_file(str(tmp_path), str(bad))


def test_import_file_no_copy_when_source_is_dest(tmp_path, sample_fif):
    # importing a file already inside <proj>/recordings keeps it in place
    proj = tmp_path / "proj"
    (proj / "recordings").mkdir(parents=True)
    dest = proj / "recordings" / "test_raw.fif"
    dest.write_bytes(sample_fif.read_bytes())
    entry = recordings.import_file(str(proj), str(dest))
    assert entry["path"] == str(dest)
    assert (proj / "recordings" / "index.json").exists()


def test_preview_time_window_and_metadata(sample_fif):
    meta = recordings.preview(str(sample_fif), t_start=0.5, t_end=1.0)
    arr = np.load(meta["npy_path"])
    # 0.5 s at 100 Hz = 50 samples (+1: crop is sample-inclusive)
    assert arr.shape[1] <= 51
    assert meta["t_start"] == 0.5
    assert meta["duration_s"] == pytest.approx(0.5, abs=0.02)
    assert meta["original_sfreq"] == 100.0
    assert meta["decimation"] >= 1


def test_preview_unsupported(tmp_path):
    bad = tmp_path / "x.nir"
    bad.write_bytes(b"x")
    with pytest.raises(ValueError, match="unsupported"):
        recordings.preview(str(bad))


def test_reader_for_error_message(tmp_path):
    with pytest.raises(ValueError, match="Supported"):
        recordings._reader_for(tmp_path / "x.xyz")
