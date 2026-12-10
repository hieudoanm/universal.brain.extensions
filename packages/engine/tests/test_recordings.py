import numpy as np
import pytest

mne = pytest.importorskip("mne")

from universal_brain_engine.datasets import recordings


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


def test_inspect(sample_fif):
    meta = recordings.inspect(str(sample_fif))
    assert meta["n_channels"] == 2
    assert meta["sfreq"] == 100.0
    assert meta["duration_s"] == pytest.approx(2.0)
    assert meta["channel_names"] == ["EEG001", "EEG002"]


def test_inspect_units_and_annotations(sample_fif):
    meta = recordings.inspect(str(sample_fif))
    assert meta["channel_units"]
    assert meta["n_annotations"] == 0
    assert meta["annotations"] == []


def test_inspect_reports_annotations(tmp_path):
    sf = 100.0
    info = mne.create_info(["EEG001"], sf, "eeg")
    raw = mne.io.RawArray(np.zeros((1, 200)), info)
    raw.set_annotations(
        mne.Annotations(onset=[0.5], duration=[0.1], description=["cue"])
    )
    p = tmp_path / "annotated.fif"
    raw.save(p, overwrite=True)
    meta = recordings.inspect(str(p))
    assert meta["n_annotations"] == 1
    assert meta["annotations"][0]["description"] == "cue"
    assert meta["annotations"][0]["onset"] == pytest.approx(0.5)


def test_preview_writes_npy(sample_fif):
    meta = recordings.preview(str(sample_fif), max_samples=500)
    arr = np.load(meta["npy_path"])
    assert arr.shape[0] == 2
    assert arr.shape[1] <= 500
    assert arr.dtype == np.float32


def test_preview_channel_selection(sample_fif):
    meta = recordings.preview(str(sample_fif), channel_names=["EEG001"])
    arr = np.load(meta["npy_path"])
    assert arr.shape[0] == 1
    assert meta["channel_names"] == ["EEG001"]


def test_unsupported_format(tmp_path):
    bad = tmp_path / "x.txt"
    bad.write_text("nope")
    with pytest.raises(ValueError, match="unsupported"):
        recordings.inspect(str(bad))


def test_validate_ok(sample_fif):
    rep = recordings.validate(str(sample_fif))
    assert rep["valid"] is True
    assert rep["errors"] == []
    assert rep["info"]["n_channels"] == 2


def test_validate_missing_and_unsupported(tmp_path):
    rep = recordings.validate(str(tmp_path / "nope.fif"))
    assert rep["valid"] is False
    bad = tmp_path / "x.txt"
    bad.write_text("nope")
    rep = recordings.validate(str(bad))
    assert rep["valid"] is False
    assert "unsupported" in rep["errors"][0]


def test_preprocess(tmp_path, sample_fif):
    from universal_brain_engine.datasets import preprocess

    out = tmp_path / "pre" / "pre_raw.fif"
    res = preprocess.run(
        str(sample_fif), str(out), highpass=1.0, lowpass=30.0, resample=50.0
    )
    assert res["info"]["sfreq"] == pytest.approx(50.0)
    assert out.exists()


def test_umap_and_cluster(tmp_path):
    from universal_brain_engine.analytics import embeddings

    npy = tmp_path / "emb.npy"
    np.save(npy, np.random.default_rng(0).normal(size=(20, 8)))
    u = embeddings.umap(str(npy), n_components=2, random_state=0)
    assert len(u["coords"]) == 20
    c = embeddings.cluster(str(npy), n_clusters=3, random_state=0)
    assert len(c["labels"]) == 20


def test_analytics_pca(tmp_path):
    np.save(tmp_path / "emb_mean.npy", np.random.default_rng(0).normal(size=(20, 768)))
    from universal_brain_engine.analytics import embeddings

    res = embeddings.pca(str(tmp_path / "emb_mean.npy"), n_components=3)
    assert res["coords"][0] and len(res["coords"]) == 20
    assert len(res["coords"][0]) == 3
    assert (
        abs(sum(res["explained_variance_ratio"]) - res["cum_explained_variance"]) < 1e-6
    )


def test_brain_sensors(sample_fif):
    from universal_brain_engine import brain

    res = brain.sensors(str(sample_fif))
    assert res["n_channels"] == 2
    assert res["coordinate_frame"]


def test_tsne(tmp_path):
    from universal_brain_engine.analytics import embeddings

    npy = tmp_path / "emb.npy"
    np.save(npy, np.random.default_rng(0).normal(size=(25, 8)))
    t = embeddings.tsne(str(npy), n_components=2, random_state=0)
    assert len(t["coords"]) == 25
    assert len(t["coords"][0]) == 2


def test_bandpower(tmp_path, sample_fif):
    from universal_brain_engine.analytics import features

    res = features.bandpower(str(sample_fif), str(tmp_path / "feat"), window_s=1.0)
    arr = np.load(res["npy_path"])
    assert arr.shape[0] == res["n_windows"]
    assert arr.shape[1] == res["shape"][1]


def test_dataset_fetchers():
    from universal_brain_engine.datasets import fetch

    names = fetch.available()
    assert "sample" in names and "eegbci" in names
    with pytest.raises(ValueError, match="unknown dataset"):
        fetch.fetch("does_not_exist")
