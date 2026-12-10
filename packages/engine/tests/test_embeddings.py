import numpy as np
import pytest

sklearn = pytest.importorskip("sklearn")

from universal_brain_engine.analytics import embeddings


def test_load_matrix_pools_token_axis(tmp_path):
    arr = np.random.default_rng(0).normal(size=(4, 7, 3))
    p = tmp_path / "tok.npy"
    np.save(p, arr)
    X, name = embeddings._load_matrix(str(p))
    assert X.shape == (4, 3)
    assert name == "tok.npy"
    np.testing.assert_allclose(X, arr.mean(axis=1), atol=1e-6)


def test_load_matrix_rejects_1d(tmp_path):
    p = tmp_path / "bad.npy"
    np.save(p, np.arange(5))
    with pytest.raises(ValueError, match="expected 2-D or 3-D"):
        embeddings._load_matrix(str(p))


def test_list_embeddings_finds_pooled_skips_tokens(tmp_path):
    emb = tmp_path / "recordings" / "rec" / "embeddings"
    emb.mkdir(parents=True)
    np.save(emb / "rec__tiny__eeg_mean.npy", np.zeros((5, 4)))
    np.save(emb / "rec__tiny__eeg_tokens.npy", np.zeros((5, 9, 4)))
    (emb / "rec__tiny__eeg_meta.json").write_text('{"starts": []}')
    np.save(emb / "corrupt_mean.npy", np.zeros((2, 2)))
    # corrupt the file after writing so mmap load fails? mmap on valid npy
    # still succeeds — instead write garbage bytes
    (emb / "corrupt_mean.npy").write_bytes(b"not an npy")

    out = embeddings.list_embeddings(str(tmp_path))
    names = [e["name"] for e in out]
    assert names == ["rec__tiny__eeg_mean.npy"]
    e = out[0]
    assert e["shape"] == [5, 4]
    assert e["size_bytes"] > 0
    assert e["tokens_path"].endswith("rec__tiny__eeg_tokens.npy")
    assert e["meta_path"].endswith("rec__tiny__eeg_meta.json")


def test_list_embeddings_no_tokens_siblings(tmp_path):
    emb = tmp_path / "x" / "embeddings"
    emb.mkdir(parents=True)
    np.save(emb / "lonely_mean.npy", np.zeros((3, 2)))
    out = embeddings.list_embeddings(str(tmp_path))
    assert len(out) == 1
    assert out[0]["tokens_path"] is None
    assert out[0]["meta_path"] is None


def test_list_embeddings_finds_nested_run_dirs(tmp_path):
    run = tmp_path / "recordings" / "rec" / "embeddings" / "run_20260101T000000_abc123"
    run.mkdir(parents=True)
    np.save(run / "rec__tiny__eeg_mean.npy", np.zeros((5, 4)))
    np.save(run / "rec__tiny__eeg_tokens.npy", np.zeros((5, 9, 4)))
    (run / "rec__tiny__eeg_meta.json").write_text("{}")
    out = embeddings.list_embeddings(str(tmp_path))
    assert [e["name"] for e in out] == ["rec__tiny__eeg_mean.npy"]
    assert "run_20260101" in out[0]["path"]


def test_list_embeddings_empty_project(tmp_path):
    assert embeddings.list_embeddings(str(tmp_path)) == []


def test_pca_clamps_components(tmp_path):
    np.save(tmp_path / "e.npy", np.random.default_rng(0).normal(size=(6, 4)))
    res = embeddings.pca(str(tmp_path / "e.npy"), n_components=99)
    assert res["n_components"] == 4
    assert res["input_shape"] == [6, 4]
    assert len(res["coords"]) == 6
    assert len(res["coords"][0]) == 4
    assert res["cum_explained_variance"] <= 1.0 + 1e-6
