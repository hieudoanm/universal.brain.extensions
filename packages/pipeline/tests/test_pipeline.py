import json
from pathlib import Path

import pytest

from universal_brain_flow import Dataset, Pipeline
from universal_brain_flow.cli import main
from universal_brain_flow.pipeline import STAGES


def _fif(path: Path) -> Path:
    import mne
    import numpy as np

    sfreq, n_ch, n_t = 100.0, 4, 200
    data = np.random.RandomState(0).randn(n_ch, n_t).astype(np.float32)
    info = mne.create_info([f"EEG{i:03d}" for i in range(n_ch)], sfreq, "eeg")
    raw = mne.io.RawArray(data, info)
    raw.save(str(path), overwrite=True)
    return path


def test_dataset_open_and_validate(tmp_path):
    ds = Dataset.open(_fif(tmp_path / "a_raw.fif"))
    assert ds.valid
    assert ds.info["n_channels"] == 4
    assert ds.info["sfreq"] == pytest.approx(100.0)


def test_dataset_open_missing_file(tmp_path):
    ds = Dataset.open(tmp_path / "nope.fif")
    assert not ds.valid


def test_pipeline_unknown_stage():
    with pytest.raises(ValueError):
        Pipeline([{"name": "bogus"}])


def test_pipeline_validate_only(tmp_path, capsys):
    fif = _fif(tmp_path / "b_raw.fif")
    out = tmp_path / "out"
    rec = Pipeline([{"name": "validate"}]).run(fif, out)
    assert rec["status"] == "completed"
    assert (out / "experiment.json").exists()
    assert rec["dataset"]["sha256"]


def test_pipeline_fails_on_invalid_dataset(tmp_path):
    bad = tmp_path / "bad.txt"
    bad.write_text("not a recording")
    out = tmp_path / "out"
    with pytest.raises(RuntimeError, match="dataset invalid|unsupported"):
        Pipeline([{"name": "validate"}]).run(bad, out)
    assert json.loads((out / "experiment.json").read_text())["status"] == "failed"


def test_pipeline_embed_writes_record(tmp_path, monkeypatch):
    """embed stage is exercised end-to-end only with a checkpoint; stub it."""
    fif = _fif(tmp_path / "c_raw.fif")
    fake = {
        "tokens_path": "t.npy",
        "pooled_path": "m.npy",
        "shape": [1, 4],
        "dtype": "float32",
        "device": "cpu",
    }
    monkeypatch.setattr(
        "universal_brain_engine.models.inference.run_inference", lambda *a, **k: fake
    )
    rec = Pipeline([{"name": "embed"}]).run(fif, tmp_path / "out")
    assert rec["status"] == "completed"
    assert rec["stages"][0]["outputs"]["pooled_path"] == "m.npy"


def test_cli_dataset_inspect(tmp_path, capsys):
    fif = _fif(tmp_path / "d_raw.fif")
    assert main(["dataset", "inspect", str(fif)]) == 0
    info = json.loads(capsys.readouterr().out)
    assert info["format"] == "fif"


def test_stages_tuple():
    assert set(STAGES) == {
        "validate",
        "preprocess",
        "features",
        "embed",
        "pca",
        "umap",
        "tsne",
        "cluster",
        "experiment",
    }


def test_load_and_compare_records(tmp_path):
    from universal_brain_flow.pipeline import compare, load_record

    rec = Pipeline([{"name": "validate"}]).run(
        _fif(tmp_path / "e_raw.fif"), tmp_path / "out_a"
    )
    loaded = load_record(tmp_path / "out_a")
    assert loaded["id"] == rec["id"]
    diff = compare(tmp_path / "out_a", tmp_path / "out_a")
    assert diff["metrics"] == {}


def test_analysis_umap_and_cluster(tmp_path):
    import numpy as np
    from universal_brain_engine.analytics import embeddings

    npy = tmp_path / "emb.npy"
    np.save(npy, np.random.RandomState(0).randn(25, 8))
    u = embeddings.umap(str(npy), n_components=2, random_state=0)
    assert len(u["coords"]) == 25 and len(u["coords"][0]) == 2
    c = embeddings.cluster(str(npy), n_clusters=3, random_state=0)
    assert len(c["labels"]) == 25
    assert (
        c["cluster_sizes"]["0"] + c["cluster_sizes"]["1"] + c["cluster_sizes"]["2"]
        == 25
    )


def test_preprocess_stage(tmp_path):
    import mne
    import numpy as np

    info = mne.create_info(["EEG1"], 200.0, "eeg")
    raw = mne.io.RawArray(np.random.randn(1, 4000) * 1e-6, info)
    src = tmp_path / "src_raw.fif"
    raw.save(src)
    out = tmp_path / "out"
    rec = Pipeline(
        [
            {"name": "preprocess", "params": {"highpass": 1.0, "resample": 100.0}},
        ]
    ).run(src, out)
    assert rec["status"] == "completed"
    stage = rec["stages"][0]["result"]
    assert stage["info"]["sfreq"] == pytest.approx(100.0)
    assert (out / "preprocessed.fif").exists()


def test_custom_stage_registry(tmp_path):
    from universal_brain_flow.pipeline import CUSTOM_STAGES, register_stage

    def echo(ctx):
        return {"saw_dataset": ctx["dataset"].name, "param": ctx["params"].get("x")}

    register_stage("echo", echo)
    try:
        rec = Pipeline([{"name": "echo", "params": {"x": 1}}]).run(
            _fif(tmp_path / "f_raw.fif"), tmp_path / "out"
        )
        assert rec["stages"][0]["result"]["saw_dataset"] == "f_raw.fif"
        assert "echo" in CUSTOM_STAGES
    finally:
        CUSTOM_STAGES.pop("echo", None)


def test_features_stage(tmp_path):
    import mne
    import numpy as np

    info = mne.create_info(["EEG1", "EEG2"], 100.0, "eeg")
    raw = mne.io.RawArray(np.random.RandomState(0).randn(2, 2000) * 1e-6, info)
    src = tmp_path / "feat_raw.fif"
    raw.save(src)
    rec = Pipeline(
        [
            {"name": "features", "params": {"window_s": 2.0}},
            {
                "name": "experiment",
                "params": {
                    "model": "logistic_regression",
                    "split": "block",
                    "label_source": "synthetic",
                },
            },
        ]
    ).run(src, tmp_path / "out")
    assert rec["status"] == "completed"
    assert (tmp_path / "out" / "feat_raw_bandpower.npy").exists()


def test_custom_stage_ctx_mutation_propagates(tmp_path):
    """§9.1: custom stages may mutate ctx — data_path must reach later stages."""
    from universal_brain_flow.pipeline import CUSTOM_STAGES, register_stage

    seen = {}

    def rewrite(ctx):
        ctx["pooled_path"] = str(ctx["out_dir"] / "marker.txt")
        (ctx["out_dir"] / "marker.txt").write_text("x")
        return {"mutated": True}

    def read_ctx(ctx):
        seen["pooled_path"] = ctx.get("pooled_path")
        seen["has_params"] = "params" in ctx
        return {"ok": True}

    register_stage("rewrite", rewrite)
    register_stage("read_ctx", read_ctx)
    try:
        Pipeline([{"name": "rewrite"}, {"name": "read_ctx", "params": {"a": 1}}]).run(
            _fif(tmp_path / "f_raw.fif"), tmp_path / "out"
        )
        assert seen["pooled_path"].endswith("marker.txt")
        assert seen["has_params"] is True  # params injected during the call
    finally:
        CUSTOM_STAGES.pop("rewrite", None)
        CUSTOM_STAGES.pop("read_ctx", None)


def test_record_has_stage_timings_and_artifact_manifest(tmp_path):
    """§9.3: experiment.json records per-stage duration + checksummed outputs."""
    rec = Pipeline([{"name": "validate"}]).run(
        _fif(tmp_path / "g_raw.fif"), tmp_path / "out"
    )
    stage = rec["stages"][0]
    assert stage["duration_s"] >= 0
    # validate writes nothing → manifest may be empty, but the key exists
    assert "artifacts" in rec


def test_pipeline_config_serialisation_roundtrip(tmp_path):
    """§9.3/9.4: to_dict/from_dict round-trips a pipeline definition."""
    stages = [
        {"name": "validate"},
        {"name": "pca", "params": {"components": 2}},
    ]
    p = Pipeline(stages)
    p2 = Pipeline.from_dict(p.to_dict())
    assert p2.stages == stages
