import json
from pathlib import Path

import pytest

benchmarks = pytest.importorskip("neuralbench")

from universal_brain_engine.benchmarks import runner


def test_info_shape():
    info = runner.info()
    for key in ("devices", "tasks", "models", "suites", "hardware", "fm_models"):
        assert key in info
    assert "eeg" in info["devices"]
    assert info["hardware"]["cuda_available"] in (True, False)
    assert isinstance(info["benchmark_versions"], dict)


def test_run_rejects_unknown_device(tmp_path):
    with pytest.raises(ValueError, match="device must be one of"):
        runner.run(str(tmp_path), "ecg", ["some_task"])


def test_run_rejects_empty_tasks(tmp_path):
    with pytest.raises(ValueError, match="at least one task"):
        runner.run(str(tmp_path), "eeg", [])


def test_run_non_debug_requires_cuda(tmp_path, monkeypatch):
    import torch

    if torch.cuda.is_available():
        pytest.skip("CUDA present — cannot test the refusal path")
    with pytest.raises(RuntimeError, match="require CUDA"):
        runner.run(str(tmp_path), "eeg", ["t"], debug=False)


def test_run_debug_persists_record(tmp_path, monkeypatch):
    # stub the neuralbench call so no datasets/models are downloaded
    import universal_brain_engine.benchmarks.runner as r

    monkeypatch.setattr(
        "neuralbench.run_benchmark",
        lambda **kw: [{"task": "t", "model": "m", "score": 0.5}],
    )
    rec = r.run(str(tmp_path), "eeg", ["t"], debug=True)
    assert rec["kind"] == "neuralbench"
    assert rec["n_results"] == 1
    assert rec["results"][0]["score"] == 0.5
    assert rec["record_path"].endswith(".json")
    on_disk = json.loads(Path(rec["record_path"]).read_text())
    assert on_disk["id"] == rec["id"]

    runs = r.list_runs(str(tmp_path))
    assert len(runs) == 1
    assert runs[0]["record_path"] == rec["record_path"]


def test_list_runs_empty_and_corrupt(tmp_path):
    assert runner.list_runs(str(tmp_path)) == []
    d = tmp_path / "benchmarks"
    d.mkdir()
    (d / "nb_bad.json").write_text("{oops")
    (d / "not_nb.json").write_text("{}")  # glob is nb_*.json only
    assert runner.list_runs(str(tmp_path)) == []
