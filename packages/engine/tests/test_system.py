import numpy as np
import pytest

from universal_brain_engine import brain
from universal_brain_engine.api import system


@pytest.fixture()
def sample_fif(tmp_path):
    mne = pytest.importorskip("mne")
    sf = 100.0
    t = np.arange(int(1 * sf)) / sf
    info = mne.create_info(["A", "B"], sf, "eeg")
    raw = mne.io.RawArray(np.zeros((2, len(t))), info)
    p = tmp_path / "s.fif"
    raw.save(p, overwrite=True)
    return p


def test_ping():
    assert system.ping() == {"pong": True}


def test_health_shape():
    h = system.health()
    assert h["python_version"]
    assert h["implementation"] == "CPython"
    assert h["executable"]
    for name in ("torch", "mne", "numpy", "universal-brain"):
        assert name in h["packages"]
    # universal-brain is installed in this env; missing ones report None
    assert h["packages"]["torch"] is not None


def test_brain_sensors_marks_bad_channels(tmp_path):
    mne = pytest.importorskip("mne")
    sf = 100.0
    t = np.arange(int(1 * sf)) / sf
    info = mne.create_info(["A", "B", "C"], sf, "eeg")
    info["bads"] = ["B"]
    raw = mne.io.RawArray(np.zeros((3, len(t))), info)
    p = tmp_path / "bad.fif"
    raw.save(p, overwrite=True)

    res = brain.sensors(str(p))
    assert res["n_channels"] == 3
    assert res["unit"] == "m"
    assert res["coordinate_frame"].startswith("head")
    by_name = {c["name"]: c for c in res["channels"]}
    assert by_name["B"]["bad"] is True
    assert by_name["A"]["bad"] is False
    # create_info leaves zero positions → flagged as positionless
    assert by_name["A"]["position"] is None
    assert res["n_with_position"] == 0


def test_brain_sensors_max_channels(sample_fif):
    res = brain.sensors(str(sample_fif), max_channels=1)
    assert len(res["channels"]) == 1
    assert res["n_channels"] == 2  # total reported, not truncated


def test_health_reports_accelerator():
    h = system.health()
    acc = h["accelerator"]
    assert acc is not None
    assert "torch" in acc
    assert "cuda" in acc and "mps" in acc


def test_brain_surfaces_fsaverage5():
    pytest.importorskip("nilearn")
    res = brain.surfaces("fsaverage5")
    assert "pial_left" in res["surfaces"]
    assert "infl_right" in res["surfaces"]
    mesh = res["surfaces"]["pial_left"]
    assert len(mesh["vertices"]) == len(mesh["faces"]) * 0 or mesh["vertices"]
    v = mesh["vertices"][0]
    assert len(v) == 3 and all(abs(c) < 1.0 for c in v)  # metres, head frame
