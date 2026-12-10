import json
from pathlib import Path

import numpy as np

from universal_brain_flow.cli import main


def _fif(path: Path) -> Path:
    import mne

    info = mne.create_info([f"EEG{i}" for i in range(4)], 100.0, "eeg")
    raw = mne.io.RawArray(
        np.random.RandomState(0).randn(4, 2000).astype(np.float32) * 1e-6, info
    )
    raw.save(str(path), overwrite=True)
    return path


def _npy(path: Path, shape=(20, 8)) -> Path:
    np.save(path, np.random.RandomState(0).randn(*shape))
    return path


def test_dataset_validate_ok_and_bad(tmp_path, capsys):
    fif = _fif(tmp_path / "a_raw.fif")
    assert main(["dataset", "validate", str(fif)]) == 0
    rep = json.loads(capsys.readouterr().out)
    assert rep["valid"] is True
    bad = tmp_path / "bad.txt"
    bad.write_text("x")
    assert main(["dataset", "validate", str(bad)]) == 1


def test_dataset_fetch_and_fetchers(tmp_path, monkeypatch, capsys):
    from universal_brain_flow import cli

    monkeypatch.setattr(
        cli.fetch_api, "fetch", lambda name: {"dataset": name, "path": "/data/x"}
    )
    assert main(["dataset", "fetch", "sample"]) == 0
    assert json.loads(capsys.readouterr().out)["path"] == "/data/x"
    assert main(["dataset", "fetchers"]) == 0
    assert "sample" in json.loads(capsys.readouterr().out)["fetchers"]


def test_preprocess_command(tmp_path, capsys):
    fif = _fif(tmp_path / "p_raw.fif")
    out = tmp_path / "pre" / "out.fif"
    assert (
        main(["preprocess", str(fif), str(out), "--highpass", "1", "--lowpass", "30"])
        == 0
    )
    rep = json.loads(capsys.readouterr().out)
    assert rep["info"]["n_channels"] == 4
    assert Path(rep["output"]).exists()


def test_analysis_commands(tmp_path, capsys):
    npy = _npy(tmp_path / "e.npy")
    out = tmp_path / "ana"
    for cmd, extra in [
        ("pca", ["--components", "2"]),
        ("umap", ["--components", "2"]),
        ("tsne", ["--components", "2"]),
        ("cluster", ["--clusters", "3"]),
    ]:
        assert main(["analysis", cmd, str(npy), "--out", str(out)] + extra) == 0
        capsys.readouterr()
    assert (out / "pca_coords.npy").exists()
    assert (out / "cluster_result.json").exists()


def test_experiment_run_list_show_compare(tmp_path, capsys):
    emb = _npy(tmp_path / "emb_mean.npy", shape=(16, 8))
    proj = tmp_path / "proj"
    proj.mkdir()
    rc = main(
        [
            "experiment",
            "run",
            "--project-root",
            str(proj),
            "--embedding",
            str(emb),
            "--model",
            "logistic_regression",
            "--split",
            "block",
            "--label-source",
            "synthetic",
            "--seed",
            "0",
        ]
    )
    assert rc == 0
    rec = json.loads(capsys.readouterr().out)
    assert rec["id"]

    assert (
        main(
            [
                "experiment",
                "run",
                "--project-root",
                str(proj),
                "--embedding",
                str(emb),
                "--label-source",
                "synthetic",
                "--seed",
                "1",
            ]
        )
        == 0
    )
    capsys.readouterr()

    assert main(["experiment", "list", str(proj)]) == 0
    listed = json.loads(capsys.readouterr().out)
    assert len(listed) == 2

    # show needs a pipeline out_dir with experiment.json — make one
    pipe_out = tmp_path / "pipe"
    from universal_brain_flow.pipeline import Pipeline, compare, load_record

    Pipeline([{"name": "validate"}]).run(_fif(tmp_path / "v_raw.fif"), pipe_out)
    assert main(["experiment", "show", str(pipe_out)]) == 0
    shown = json.loads(capsys.readouterr().out)
    assert shown["status"] == "completed"

    # compare two pipeline records
    pipe_out2 = tmp_path / "pipe2"
    Pipeline([{"name": "validate"}]).run(_fif(tmp_path / "w_raw.fif"), pipe_out2)
    assert main(["experiment", "compare", str(pipe_out), str(pipe_out2)]) == 0
    diff = json.loads(capsys.readouterr().out)
    assert "metrics" in diff
    assert load_record(pipe_out)["id"]
    c = compare(pipe_out, pipe_out2)
    assert c["a"]["id"] != c["b"]["id"]


def test_export_command(tmp_path, capsys):
    src = tmp_path / "src"
    src.mkdir()
    (src / "experiment.json").write_text("{}")
    np.save(src / "x.npy", np.zeros(3))
    (src / "skip.bin").write_bytes(b"\x00")
    dst = tmp_path / "dst"
    assert main(["export", "--from", str(src), "--to", str(dst)]) == 0
    rep = json.loads(capsys.readouterr().out)
    assert rep["exported"] == 2
    assert (dst / "experiment.json").exists()
    assert not (dst / "skip.bin").exists()


def test_pipeline_flags_and_config(tmp_path, capsys):
    fif = _fif(tmp_path / "c_raw.fif")
    out = tmp_path / "out"
    assert (
        main(
            [
                "pipeline",
                "--stages",
                "validate",
                "--dataset",
                str(fif),
                "--out",
                str(out),
            ]
        )
        == 0
    )
    rep = json.loads(capsys.readouterr().out)
    assert rep["status"] == "completed"

    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(
        f"dataset: {fif}\nout_dir: {tmp_path / 'out2'}\nstages:\n  - name: validate\n"
    )
    assert main(["pipeline", "--config", str(cfg)]) == 0
    capsys.readouterr()


def test_pipeline_requires_dataset(capsys):
    assert main(["pipeline", "--stages", "validate"]) == 2
