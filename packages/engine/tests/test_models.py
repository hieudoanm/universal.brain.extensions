import json
from pathlib import Path

import numpy as np
import pytest

from universal_brain_engine.models import catalogue, inference, manager


def test_catalogue_contents():
    cat = catalogue.catalogue()
    ids = [m["id"] for m in cat["models"]]
    assert ids == ["xtiny", "tiny", "small", "base", "large"]
    assert cat["devices"] == catalogue.DEVICES
    for m in cat["models"][:-1]:
        assert m["available"] is True
        assert m["hf_repo"].startswith("facebook/universal-brain-")
    assert cat["models"][-1]["available"] is False
    assert cat["models"][-1]["unavailable_reason"]


def test_manager_unknown_size():
    with pytest.raises(ValueError, match="unknown model size"):
        manager._repo("enormous")
    with pytest.raises(ValueError, match="unknown model size"):
        manager.download("enormous")


def test_manager_status_empty_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HOME", str(tmp_path))
    out = manager.status()
    assert set(out["models"]) == set(catalogue.SIZES)
    for s in out["models"].values():
        assert s["downloaded"] is False
        assert s["size_bytes"] == 0


def test_manager_status_detects_snapshot(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HOME", str(tmp_path))
    # fake a completed snapshot for xtiny
    ref = tmp_path / "hub" / "models--facebook--universal-brain-xtiny" / "refs" / "main"
    ref.parent.mkdir(parents=True)
    ref.write_text("abc123")
    blob = tmp_path / "hub" / "models--facebook--universal-brain-xtiny" / "blobs" / "b1"
    blob.parent.mkdir(parents=True)
    blob.write_bytes(b"x" * 100)

    out = manager.status()
    xt = out["models"]["xtiny"]
    assert xt["downloaded"] is True
    assert xt["size_bytes"] == 100
    assert out["models"]["base"]["downloaded"] is False


def test_manager_download_calls_snapshot(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setenv("HF_HOME", str(tmp_path))

    import huggingface_hub

    monkeypatch.setattr(
        huggingface_hub,
        "snapshot_download",
        lambda repo, **kw: calls.append(repo),
    )
    events = []
    res = manager.download(
        "tiny", progress_cb=lambda repo, done, total: events.append((repo, done))
    )
    assert calls == ["facebook/universal-brain-tiny"]
    assert res["size"] == "tiny"
    assert res["repo"] == "facebook/universal-brain-tiny"
    assert "status" in res
    # final progress callback fires after download completes
    assert events and events[-1][0] == "facebook/universal-brain-tiny"


class _FakeTensor:
    """Minimal stand-in for the torch tensor run_inference needs."""

    def __init__(self, arr):
        import torch

        self._t = torch.tensor(arr, dtype=torch.float32)

    @property
    def device(self):
        return self._t.device

    def float(self):
        return self._t.float()

    def to(self, _):
        return self._t

    def cpu(self):
        return self._t.cpu()

    def numpy(self):
        return self._t.numpy()


class _FakeParam:
    device = None  # set in test via torch.device


class _FakeEncoder:
    def __init__(self, tokens):
        self._tokens = tokens
        self._params = [_FakeParam()]

    def parameters(self):
        return iter(self._params)

    def __call__(self, **_inputs):
        return self._tokens


def _stub_models(monkeypatch, tokens):
    import torch

    _FakeParam.device = torch.device("cpu")
    processor_calls = []
    inference._processors.clear()
    inference._encoders.clear()
    inference._processors[("tiny", "eeg")] = lambda *a, **kw: (
        processor_calls.append((a, kw)) or {"x": 1}
    )
    inference._encoders[("tiny", "eeg")] = _FakeEncoder(_FakeTensor(tokens))
    return processor_calls


def test_inference_validation():
    with pytest.raises(ValueError, match="unknown model size"):
        inference.run_inference("x.fif", "huge", "eeg")
    with pytest.raises(ValueError, match="unknown device"):
        inference.run_inference("x.fif", "tiny", "eeg-ish")
    with pytest.raises(FileNotFoundError, match="not a file"):
        inference.run_inference("/nonexistent/x.fif", "tiny", "eeg", starts=[0.0])


def test_inference_runs_and_writes_artifacts(tmp_path, monkeypatch):
    rec = tmp_path / "rec.fif"
    rec.write_bytes(b"fake")
    # (windows, tokens, dim) token tensor → pooled to (windows, dim)
    _stub_models(monkeypatch, np.random.default_rng(0).normal(size=(3, 5, 8)))

    progress = []
    res = inference.run_inference(
        str(rec),
        "tiny",
        "eeg",
        starts=[0.0, 8.0, 16.0],
        duration=8.0,
        progress_cb=lambda s, f, d: progress.append((s, f)),
    )

    assert res["windows"] == 3
    assert res["token_dim"] == 8
    assert res["pooled_shape"] == [3, 8]
    assert res["tokens_shape"] == [3, 5, 8]
    assert res["compute_device"] == "cpu"
    assert np.load(res["pooled_path"]).shape == (3, 8)
    assert np.load(res["tokens_path"]).shape == (3, 5, 8)
    meta = json.loads(Path(res["meta_path"]).read_text())
    assert meta["starts"] == [0.0, 8.0, 16.0]
    assert meta["model_size"] == "tiny"
    # progress stages in order, ending at done/1.0
    stages = [s for s, _ in progress]
    assert stages[0] == "processor" and stages[-1] == "done"
    assert progress[-1][1] == 1.0


def test_inference_caps_windows_at_max(tmp_path, monkeypatch):
    rec = tmp_path / "rec.fif"
    rec.write_bytes(b"fake")
    _stub_models(monkeypatch, np.zeros((40, 2, 4)))
    res = inference.run_inference(
        str(rec),
        "tiny",
        "eeg",
        starts=[float(i) for i in range(40)],
        max_windows=10,
    )
    assert res["windows"] == 10
    assert res["starts_s"] == [float(i) for i in range(10)]


def test_inference_processor_cache_reuse(tmp_path, monkeypatch):
    rec = tmp_path / "rec.fif"
    rec.write_bytes(b"fake")
    calls = _stub_models(monkeypatch, np.zeros((1, 1, 2)))
    inference.run_inference(str(rec), "tiny", "eeg", starts=[0.0])
    inference.run_inference(str(rec), "tiny", "eeg", starts=[0.0])
    assert len(calls) == 2  # processor called per run, but only loaded once
    inference.unload_all()
    assert inference._processors == {} and inference._encoders == {}


def test_catalogue_exposes_modality_contract():
    from universal_brain_engine.models.catalogue import MODALITIES

    assert set(MODALITIES) == set(inference.DEVICES)
    for m in MODALITIES.values():
        assert m["window_s"] > 0 and m["expected_sfreq"] > 0
        assert m["formats"]


def test_inference_duration_defaults_per_modality(tmp_path, monkeypatch):
    rec = tmp_path / "rec.fif"
    rec.write_bytes(b"fake")
    calls = _stub_models(monkeypatch, np.zeros((1, 1, 2)))

    inference.run_inference(str(rec), "tiny", "eeg", starts=[0.0])
    assert calls[-1][1]["duration"] == 8.0  # eeg default

    # same stubbed models serve the fmri device → 16 s default
    inference._processors[("tiny", "fmri")] = inference._processors[("tiny", "eeg")]
    inference._encoders[("tiny", "fmri")] = inference._encoders[("tiny", "eeg")]
    res = inference.run_inference(str(rec), "tiny", "fmri", starts=[0.0])
    assert calls[-1][1]["duration"] == 16.0
    assert res["window_duration_s"] == 16.0


def test_inference_explicit_duration_wins(tmp_path, monkeypatch):
    rec = tmp_path / "rec.fif"
    rec.write_bytes(b"fake")
    calls = _stub_models(monkeypatch, np.zeros((1, 1, 2)))
    inference._processors[("tiny", "fmri")] = inference._processors[("tiny", "eeg")]
    inference._encoders[("tiny", "fmri")] = inference._encoders[("tiny", "eeg")]
    inference.run_inference(str(rec), "tiny", "fmri", starts=[0.0], duration=4.0)
    assert calls[-1][1]["duration"] == 4.0


def test_inference_run_dirs_are_immutable_and_manifested(tmp_path, monkeypatch):
    rec = tmp_path / "rec.fif"
    rec.write_bytes(b"fake")
    _stub_models(monkeypatch, np.zeros((1, 1, 2)))

    r1 = inference.run_inference(str(rec), "tiny", "eeg", starts=[0.0])
    r2 = inference.run_inference(str(rec), "tiny", "eeg", starts=[0.0])

    # §8: each run gets its own directory; nothing is overwritten.
    assert r1["run_id"] != r2["run_id"]
    assert Path(r1["pooled_path"]).parent != Path(r2["pooled_path"]).parent
    assert Path(r1["pooled_path"]).exists() and Path(r2["pooled_path"]).exists()

    meta = json.loads(Path(r1["meta_path"]).read_text())
    assert meta["created_at"]
    assert meta["sfreq_warning"] is None  # fake file → sfreq unknown
    assert set(meta["manifest"]) == {"tokens", "pooled"}
    assert len(meta["manifest"]["pooled"]["sha256"]) == 64


def test_inference_writes_structured_manifest(tmp_path, monkeypatch):
    """§5.1: manifest.json records reproducibility-level provenance."""
    rec = tmp_path / "rec.fif"
    rec.write_bytes(b"fake")
    _stub_models(monkeypatch, np.zeros((1, 1, 2)))

    res = inference.run_inference(str(rec), "tiny", "eeg", starts=[0.0])
    doc = json.loads(Path(res["manifest_path"]).read_text())

    assert doc["manifest_version"] == 1
    assert doc["run_id"] == res["run_id"]
    # honest reproducibility level — configuration, not bitwise
    assert doc["reproducibility"]["level"] == "configuration"
    # input referenced by checksum, not duplicated
    assert len(doc["input"]["sha256"]) == 64
    assert doc["input"]["size_bytes"] == rec.stat().st_size
    assert doc["model"]["size"] == "tiny" and doc["model"]["device"] == "eeg"
    assert doc["preprocessing"]["n_windows"] == 1
    assert doc["preprocessing"]["starts_s"] == [0.0]
    assert doc["software"]["python"]
    assert "git_commit" in doc["software"]
    assert doc["execution"]["compute_device"] == "cpu"
    assert set(doc["artifacts"]) == {"tokens", "pooled"}
    # inspect of a fake file is best-effort, never fatal
    assert "signal" in doc and "windowing" in doc and "events" in doc
