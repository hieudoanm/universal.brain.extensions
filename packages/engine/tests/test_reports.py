import csv
import json
from pathlib import Path

import pytest

from universal_brain_engine.reports import generator


@pytest.fixture()
def exp_record(tmp_path):
    rec = {
        "id": "abc123",
        "created_at": "2026-01-01T00:00:00Z",
        "project_root": str(tmp_path),
        "embedding_path": "/x/rec__tiny__eeg_mean.npy",
        "recording": "/x/rec.fif",
        "label_source": "events",
        "model": "logistic_regression",
        "split": "block",
        "seed": 0,
        "train_size": 30,
        "test_size_actual": 10,
        "n_dropped": 0,
        "n_labels": 2,
        "is_classification": True,
        "metrics": {"accuracy": 0.9, "f1_macro": 0.85},
        "cv": {"folds": 3, "scores": [0.8, 0.9, 1.0], "mean": 0.9},
        "warnings": ["temporal split"],
        "versions": {"sklearn": "1.6"},
    }
    p = tmp_path / "experiments" / "exp_abc123.json"
    p.parent.mkdir(parents=True)
    p.write_text(json.dumps(rec))
    return rec, "experiments/exp_abc123.json"


@pytest.fixture()
def nb_record(tmp_path):
    rec = {
        "id": "nb999",
        "created_at": "2026-01-02T00:00:00Z",
        "kind": "neuralbench",
        "device": "eeg",
        "tasks": ["seizure", "pdr"],
        "models": ["bbl"],
        "debug": True,
        "n_results": 2,
        "results": [{"task": "seizure", "score": 0.7}],
    }
    p = tmp_path / "benchmarks" / "nb_nb999.json"
    p.parent.mkdir(parents=True)
    p.write_text(json.dumps(rec))
    return rec, "benchmarks/nb_nb999.json"


def test_load_record_absolute_and_relative(tmp_path, exp_record):
    _, rel = exp_record
    abs_p = tmp_path / rel
    assert generator._load_record(str(tmp_path), rel)["id"] == "abc123"
    assert generator._load_record(str(tmp_path), str(abs_p))["id"] == "abc123"
    with pytest.raises(FileNotFoundError, match="record not found"):
        generator._load_record(str(tmp_path), "experiments/nope.json")


def test_export_markdown(tmp_path, exp_record):
    _, rel = exp_record
    out = generator.export_report(str(tmp_path), rel, fmt="markdown")
    assert out["path"].endswith("report_abc123.md")
    text = Path(out["path"]).read_text()
    assert "# Decoding experiment abc123" in text
    assert "| accuracy | 0.9000 |" in text
    assert "cv_fold_0" in text and "cv_mean" in text
    assert "temporal split" in text
    assert "sklearn: 1.6" in text


def test_export_md_alias_and_html(tmp_path, exp_record):
    _, rel = exp_record
    md = generator.export_report(str(tmp_path), rel, fmt="md")
    assert md["path"].endswith(".md")
    html_out = generator.export_report(str(tmp_path), rel, fmt="html")
    assert html_out["path"].endswith(".html")
    body = Path(html_out["path"]).read_text()
    assert "<!doctype html>" in body
    assert "Decoding experiment" in body


def test_export_json_and_csv(tmp_path, exp_record):
    _, rel = exp_record
    j = generator.export_report(str(tmp_path), rel, fmt="json")
    assert json.loads(Path(j["path"]).read_text())["id"] == "abc123"
    c = generator.export_report(str(tmp_path), rel, fmt="csv")
    with Path(c["path"]).open() as f:
        rows = list(csv.DictReader(f))
    metrics = {r["metric"] for r in rows}
    assert {"accuracy", "f1_macro", "cv_mean"} <= metrics


def test_export_neuralbench_record(tmp_path, nb_record):
    _, rel = nb_record
    out = generator.export_report(str(tmp_path), rel, fmt="markdown")
    text = Path(out["path"]).read_text()
    assert "# NeuralBench run nb999" in text
    assert "**Device**: eeg" in text
    assert "seizure, pdr" in text
    assert "(all registered)" not in text  # models list present


def test_export_bad_format(tmp_path, exp_record):
    _, rel = exp_record
    with pytest.raises(ValueError, match="unsupported format"):
        generator.export_report(str(tmp_path), rel, fmt="docx")


def test_metrics_rows_without_cv_or_metrics():
    assert generator._metrics_rows({}) == []
    rows = generator._metrics_rows({"metrics": {"a": 1}, "cv": None})
    assert rows == [{"metric": "a", "value": 1}]


def test_list_reports(tmp_path, exp_record):
    generator.export_report(str(tmp_path), exp_record[1], fmt="markdown")
    reports = generator.list_reports(str(tmp_path))
    assert len(reports) == 1
    assert reports[0]["name"].startswith("report_")
    assert reports[0]["size_bytes"] > 0
    # subdirectories are excluded
    (tmp_path / "reports" / "subdir").mkdir()
    assert len(generator.list_reports(str(tmp_path))) == 1
    # missing dir → empty
    assert generator.list_reports(str(tmp_path / "other")) == []


def test_export_pdf(tmp_path, exp_record):
    out = generator.export_report(str(tmp_path), exp_record[1], fmt="pdf")
    assert out["path"].endswith(".pdf")
    assert Path(out["path"]).read_bytes().startswith(b"%PDF")
