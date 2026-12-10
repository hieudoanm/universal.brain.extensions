"""NIfTI/CIFTI inspect+preview via nibabel."""

import numpy as np
import pytest

nib = pytest.importorskip("nibabel")

from universal_brain_engine.datasets import recordings


def _nifti_4d(tmp_path, tr=2.0):
    aff = np.eye(4)
    aff[:3, :3] *= 3.0
    data = np.random.default_rng(0).normal(size=(6, 6, 6, 40)).astype(np.float32)
    img = nib.Nifti1Image(data, aff)
    img.header.set_zooms((3.0, 3.0, 3.0, tr))
    p = tmp_path / "func.nii.gz"
    nib.save(img, str(p))
    return p


def test_nifti_inspect_and_preview(tmp_path):
    p = _nifti_4d(tmp_path)
    info = recordings.inspect(str(p))
    assert info["kind"] == "nifti"
    assert info["sfreq"] == pytest.approx(0.5)
    assert info["n_times"] == 40
    assert info["duration_s"] == pytest.approx(80.0)
    assert info["n_channels"] == 1

    meta = recordings.preview(str(p), max_samples=100)
    arr = np.load(meta["npy_path"])
    assert arr.shape == (1, 40)
    assert meta["channel_names"] == ["mean_signal"]
    assert meta["sfreq"] == pytest.approx(0.5)


def test_nifti_scalar_has_no_preview(tmp_path):
    aff = np.eye(4)
    p = tmp_path / "map.nii"
    nib.save(
        nib.Nifti1Image(
            np.random.default_rng(0).normal(size=(4, 4, 4)).astype(np.float32), aff
        ),
        str(p),
    )
    info = recordings.inspect(str(p))
    assert info["kind"] == "nifti"
    assert info["n_channels"] == 0
    with pytest.raises(ValueError, match="4D"):
        recordings.preview(str(p))


def _dtseries(tmp_path, n_nodes=20, n_t=30, step=0.5):
    from nibabel.cifti2 import Cifti2Image
    from nibabel.cifti2.cifti2_axes import BrainModelAxis, SeriesAxis

    names = ["CORTEX_LEFT"] * (n_nodes // 2) + ["CORTEX_RIGHT"] * (n_nodes // 2)
    bma = BrainModelAxis(
        names,
        voxel=np.full((n_nodes, 3), -1),
        vertex=np.arange(n_nodes),
        nvertices={"CORTEX_LEFT": n_nodes // 2, "CORTEX_RIGHT": n_nodes // 2},
    )
    sa = SeriesAxis(0.0, step, n_t)
    data = np.random.default_rng(0).normal(size=(n_nodes, n_t)).astype(np.float32)
    p = tmp_path / "test.dtseries.nii"
    Cifti2Image(data, header=[bma, sa]).to_filename(str(p))
    return p


def test_cifti_timeseries_inspect_and_preview(tmp_path):
    p = _dtseries(tmp_path)
    info = recordings.inspect(str(p))
    assert info["kind"] == "cifti-timeseries"
    assert info["sfreq"] == pytest.approx(2.0)
    assert info["n_times"] == 30
    assert info["n_channels"] == 20

    meta = recordings.preview(str(p), max_samples=100)
    arr = np.load(meta["npy_path"])
    assert arr.shape == (20, 30)
    assert meta["sfreq"] == pytest.approx(2.0)


def test_image_files_listed(tmp_path):
    rec_dir = tmp_path / "recordings"
    rec_dir.mkdir()
    p = _nifti_4d(rec_dir)
    recs = recordings.list_recordings(str(tmp_path))
    assert any(r["path"] == str(p) for r in recs)
    assert recs[0]["format"] in {"nii.gz", "nii"}


def _dtseries_flipped(tmp_path, n_nodes=20, n_t=30, step=0.5):
    """CIFTI with (time, nodes) axis order — the less common orientation."""
    from nibabel.cifti2 import Cifti2Image
    from nibabel.cifti2.cifti2_axes import BrainModelAxis, SeriesAxis

    names = ["CORTEX_LEFT"] * (n_nodes // 2) + ["CORTEX_RIGHT"] * (n_nodes // 2)
    bma = BrainModelAxis(
        names,
        voxel=np.full((n_nodes, 3), -1),
        vertex=np.arange(n_nodes),
        nvertices={"CORTEX_LEFT": n_nodes // 2, "CORTEX_RIGHT": n_nodes // 2},
    )
    sa = SeriesAxis(0.0, step, n_t)
    data = np.random.default_rng(0).normal(size=(n_t, n_nodes)).astype(np.float32)
    p = tmp_path / "flipped.dtseries.nii"
    Cifti2Image(data, header=[sa, bma]).to_filename(str(p))
    return p


def test_cifti_flipped_orientation(tmp_path):
    p = _dtseries_flipped(tmp_path)
    info = recordings.inspect(str(p))
    assert info["kind"] == "cifti-timeseries"
    assert info["n_channels"] == 20
    assert info["n_times"] == 30
    assert info["sfreq"] == pytest.approx(2.0)

    meta = recordings.preview(str(p), max_samples=100)
    arr = np.load(meta["npy_path"])
    assert arr.shape == (20, 30)  # normalised to (nodes, time)
