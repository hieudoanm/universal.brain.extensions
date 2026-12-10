import json

from universal_brain_engine import worker


def _call(method, params=None, req_id=1):
    worker.handle_line(
        json.dumps({"id": req_id, "method": method, "params": params or {}})
    )
    worker.wait_idle()


def _last(capsys):
    out = capsys.readouterr().out.strip().splitlines()
    return json.loads(out[-1])


def test_request_without_id_is_ignored(capsys):
    worker.handle_line(json.dumps({"method": "ping", "params": {}}))
    assert capsys.readouterr().out == ""


def test_request_with_non_string_method_is_ignored(capsys):
    worker.handle_line(json.dumps({"id": 1, "method": 42, "params": {}}))
    worker.wait_idle()
    assert capsys.readouterr().out == ""


def test_handler_exception_returns_error_with_type(capsys):
    # datasets.inspect with missing params → KeyError surfaced as error
    _call("datasets.inspect", {}, req_id=7)
    res = _last(capsys)
    assert res["id"] == 7
    assert "error" in res
    assert "KeyError" in res["error"]


def test_models_status_via_worker(capsys, monkeypatch, tmp_path):
    monkeypatch.setenv("HF_HOME", str(tmp_path))
    _call("models.status", {}, req_id=8)
    res = _last(capsys)
    assert res["id"] == 8
    assert "models" in res["result"]
    assert set(res["result"]["models"]) == {"xtiny", "tiny", "small", "base"}


def test_dispatch_unknown_raises_keyerror():
    import pytest

    with pytest.raises(KeyError, match="unknown method"):
        worker.dispatch("nope", {})


def test_emit_writes_event_line(capsys):
    worker.emit("test.event", {"a": 1}, job_id="j-1")
    out = capsys.readouterr().out.strip().splitlines()
    msg = json.loads(out[-1])
    assert msg["event"]["type"] == "test.event"
    assert msg["event"]["data"] == {"a": 1}
    assert msg["event"]["job_id"] == "j-1"


def test_emit_without_job_id(capsys):
    worker.emit("test.event")
    msg = json.loads(capsys.readouterr().out.strip())
    assert "job_id" not in msg["event"]
    assert msg["event"]["data"] is None


def test_jobs_cancel_sets_event_and_check_raises():
    import threading

    ev = threading.Event()
    worker._cancel_registry["j-x"] = ev
    try:
        res = worker.dispatch("jobs.cancel", {"job_id": "j-x"})
        assert res == {"cancelled": True}
        assert ev.is_set()
        token = worker._cancel_var.set(ev)
        try:
            import pytest

            with pytest.raises(worker.JobCancelled):
                worker._check_cancel()
        finally:
            worker._cancel_var.reset(token)
    finally:
        worker._cancel_registry.pop("j-x", None)


def test_jobs_cancel_unknown_job():
    res = worker.dispatch("jobs.cancel", {"job_id": "nope"})
    assert res == {"cancelled": False}
