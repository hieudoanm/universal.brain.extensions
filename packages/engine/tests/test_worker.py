import json

from universal_brain_engine import worker


def test_ping_roundtrip(capsys):
    worker.handle_line(json.dumps({"id": 1, "method": "ping", "params": {}}))
    worker.wait_idle()
    out = capsys.readouterr().out.strip().splitlines()
    assert json.loads(out[-1]) == {"id": 1, "result": {"pong": True}}


def test_health_reports_packages(capsys):
    worker.handle_line(json.dumps({"id": 2, "method": "health", "params": {}}))
    worker.wait_idle()
    out = capsys.readouterr().out.strip().splitlines()
    result = json.loads(out[-1])["result"]
    assert result["python_version"]
    assert "torch" in result["packages"]


def test_unknown_method_returns_error(capsys):
    worker.handle_line(json.dumps({"id": 3, "method": "bogus", "params": {}}))
    worker.wait_idle()
    out = capsys.readouterr().out.strip().splitlines()
    assert "error" in json.loads(out[-1])


def test_malformed_line_is_ignored(capsys):
    worker.handle_line("not json")
    assert capsys.readouterr().out == ""


def test_models_catalogue(capsys):
    worker.handle_line(
        json.dumps({"id": 9, "method": "models.catalogue", "params": {}})
    )
    worker.wait_idle()
    out = capsys.readouterr().out.strip().splitlines()
    result = json.loads(out[-1])["result"]
    ids = [m["id"] for m in result["models"]]
    assert ids == ["xtiny", "tiny", "small", "base", "large"]
    assert result["models"][-1]["available"] is False
