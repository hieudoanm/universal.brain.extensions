"""stdio JSON-lines worker.

Protocol (one JSON object per line):
  request : {"id": <int>, "method": <str>, "params": <any>}
  response: {"id": <int>, "result": <any>} | {"id": <int>, "error": <str>}
  event   : {"event": {"type": <str>, "data": <any>, "job_id"?: <str>}}

Rust owns the process lifecycle and correlates responses by id.
"""

import contextvars
import json
import logging
import os
import sys
import threading
import traceback
from collections.abc import Callable
from typing import Any

from universal_brain_engine import brain as brain_api
from universal_brain_engine.analytics import embeddings as embeddings_api
from universal_brain_engine.analytics import features as features_api
from universal_brain_engine.api import system as system_api
from universal_brain_engine.benchmarks import runner as benchmarks_api
from universal_brain_engine.datasets import fetch as fetch_api
from universal_brain_engine.datasets import preprocess as preprocess_api
from universal_brain_engine.datasets import recordings as recordings_api
from universal_brain_engine.experiments import runner as experiments_api
from universal_brain_engine.models import catalogue as catalogue_api
from universal_brain_engine.models import inference as inference_api
from universal_brain_engine.models import manager as manager_api
from universal_brain_engine.models import streaming as streaming_api
from universal_brain_engine.reports import generator as reports_api

log = logging.getLogger("universal_brain_engine.worker")

Handler = Callable[[Any], Any]


class JobCancelled(Exception):
    """Raised inside a request thread when its job_id was cancelled."""


# Cooperative cancellation: each request thread gets a ContextVar holding a
# threading.Event; `jobs.cancel` sets it. Long-running handlers check it via
# `_check_cancel()` inside their progress callbacks. Work without progress
# callbacks (e.g. experiments.run) cannot be interrupted mid-computation —
# shortcut: per-stage checkpoints, upgrade to process isolation if needed.
_cancel_var: contextvars.ContextVar[threading.Event | None] = contextvars.ContextVar(
    "cancel_event", default=None
)
_cancel_registry: dict[str, threading.Event] = {}
_cancel_lock = threading.Lock()


def _check_cancel() -> None:
    ev = _cancel_var.get()
    if ev is not None and ev.is_set():
        raise JobCancelled("cancelled by user")


def _request_cancel(job_id: str) -> dict[str, bool]:
    with _cancel_lock:
        ev = _cancel_registry.get(job_id)
    if ev is None:
        return {"cancelled": False}
    ev.set()
    emit("job.state", {"state": "cancelling"}, job_id=job_id)
    return {"cancelled": True}


def _job_state(job_id: str | None, state: str) -> None:
    if job_id:
        emit("job.state", {"state": state}, job_id=job_id)


METHODS: dict[str, Handler] = {
    "ping": lambda _p: system_api.ping(),
    "health": lambda _p: system_api.health(),
    "jobs.cancel": lambda p: _request_cancel(str(p["job_id"])),
    # datasets.*
    "datasets.list_recordings": lambda p: recordings_api.list_recordings(
        p["project_root"]
    ),
    "datasets.import_file": lambda p: recordings_api.import_file(
        p["project_root"], p["source_path"]
    ),
    "datasets.inspect": lambda p: recordings_api.inspect(p["path"]),
    "datasets.validate": lambda p: recordings_api.validate(p["path"]),
    "datasets.preprocess": lambda p: preprocess_api.run(
        p["path"],
        p["out_path"],
        lowpass=p.get("lowpass"),
        highpass=p.get("highpass"),
        resample=p.get("resample"),
        tmin=p.get("tmin"),
        tmax=p.get("tmax"),
        interpolate_bads=bool(p.get("interpolate_bads", False)),
        cancel_cb=_check_cancel,
    ),
    "datasets.fetch": lambda p: fetch_api.fetch(p["name"]),
    "datasets.fetchers": lambda _p: {"fetchers": fetch_api.available()},
    "datasets.preview": lambda p: recordings_api.preview(
        p["path"],
        channel_names=p.get("channel_names"),
        t_start=p.get("t_start", 0.0),
        t_end=p.get("t_end"),
        max_samples=p.get("max_samples", 4000),
    ),
    # models.*
    "models.catalogue": lambda _p: catalogue_api.catalogue(),
    "models.status": lambda _p: manager_api.status(),
    "models.download": lambda p: manager_api.download(
        p["size"],
        progress_cb=lambda repo, done, total: (
            _check_cancel(),
            emit(
                "models.download.progress",
                {"repo": repo, "done": done, "total": total, "size": p["size"]},
            ),
        )[1],
    ),
    "models.inference": lambda p: inference_api.run_inference(
        p["recording_path"],
        p["size"],
        p["device"],
        starts=p.get("starts"),
        duration=p.get("duration"),
        max_windows=p.get("max_windows", 32),
        progress_cb=lambda stage, frac, detail: (
            _check_cancel(),
            emit(
                "models.inference.progress",
                {"stage": stage, "fraction": frac, "detail": detail},
                job_id=p.get("job_id"),
            ),
        )[1],
    ),
    # stream.* — live acquisition sessions (adapters are optional installs)
    "stream.adapters": lambda _p: streaming_api.adapters(),
    "stream.connect": lambda p: streaming_api.connect(p["adapter"], p.get("params")),
    "stream.state": lambda p: streaming_api.state(p["stream_id"]),
    "stream.read": lambda p: streaming_api.read(
        p["stream_id"],
        samples=p.get("samples"),
        timeout=p.get("timeout", 1.0),
    ),
    "stream.read_new": lambda p: streaming_api.read_new(
        p["stream_id"],
        samples=p.get("samples"),
        timeout=p.get("timeout", 1.0),
    ),
    "stream.infer": lambda p: streaming_api.infer(
        p["stream_id"],
        p["size"],
        p["device"],
        window_s=p.get("window_s"),
        overlap=p.get("overlap", 0.0),
        max_wait_s=p.get("max_wait_s", 30.0),
        gap_policy=p.get("gap_policy", "split"),
        on_discontinuity=p.get("on_discontinuity", "discard_pending"),
    ),
    "stream.disconnect": lambda p: streaming_api.disconnect(p["stream_id"]),
    # analytics.* / brain.*
    "embeddings.list": lambda p: embeddings_api.list_embeddings(p["project_root"]),
    "analytics.pca": lambda p: embeddings_api.pca(
        p["path"], n_components=p.get("n_components", 3)
    ),
    "analytics.umap": lambda p: embeddings_api.umap(
        p["path"],
        n_components=p.get("n_components", 2),
        n_neighbors=p.get("n_neighbors", 15),
        min_dist=p.get("min_dist", 0.1),
        random_state=p.get("random_state", 0),
    ),
    "analytics.cluster": lambda p: embeddings_api.cluster(
        p["path"],
        n_clusters=p.get("n_clusters", 4),
        random_state=p.get("random_state", 0),
    ),
    "analytics.tsne": lambda p: embeddings_api.tsne(
        p["path"],
        n_components=p.get("n_components", 2),
        perplexity=p.get("perplexity", 30.0),
        random_state=p.get("random_state", 0),
    ),
    "analytics.bandpower": lambda p: features_api.bandpower(
        p["path"],
        p.get("out_dir", "."),
        window_s=p.get("window_s", 4.0),
        max_windows=p.get("max_windows"),
    ),
    "brain.sensors": lambda p: brain_api.sensors(p["path"]),
    "brain.surfaces": lambda p: brain_api.surfaces(p.get("mesh", "fsaverage5")),
    # experiments.*
    "experiments.run": lambda p: experiments_api.run_experiment(
        p["project_root"],
        p["embedding_path"],
        model=p.get("model", "logistic_regression"),
        split=p.get("split", "block"),
        test_size=p.get("test_size", 0.25),
        seed=p.get("seed", 0),
        labels=p.get("labels"),
        label_source=p.get("label_source", "events"),
        include_codes=(set(p["include_codes"]) if p.get("include_codes") else None),
        event_policy=p.get("event_policy", "majority_overlap"),
        groups=p.get("groups"),
        cv_folds=p.get("cv_folds", 0),
        embargo_windows=p.get("embargo_windows", 0),
        validation=p.get("validation"),
        cancel_cb=_check_cancel,
    ),
    "experiments.list": lambda p: experiments_api.list_experiments(p["project_root"]),
    "experiments.compare": lambda p: experiments_api.compare(
        p["project_root"], p["a"], p["b"]
    ),
    # benchmarks.* / reports.*
    "benchmarks.info": lambda _p: benchmarks_api.info(),
    "benchmarks.run": lambda p: benchmarks_api.run(
        p["project_root"],
        p["device"],
        p["tasks"],
        models=p.get("models"),
        datasets=p.get("datasets"),
        debug=p.get("debug", True),
        download=p.get("download", False),
    ),
    "benchmarks.list": lambda p: benchmarks_api.list_runs(p["project_root"]),
    "reports.export": lambda p: reports_api.export_report(
        p["project_root"], p["record_path"], p.get("format", "markdown")
    ),
    "reports.list": lambda p: reports_api.list_reports(p["project_root"]),
}


def emit(event_type: str, data: Any = None, job_id: str | None = None) -> None:
    msg: dict[str, Any] = {"type": event_type, "data": data}
    if job_id is not None:
        msg["job_id"] = job_id
    _write({"event": msg})


_write_lock = threading.Lock()
_request_threads: set[threading.Thread] = set()
_threads_lock = threading.Lock()


def wait_idle(timeout: float = 60.0) -> None:
    """Block until all in-flight request threads finish (tests/shutdown)."""
    import time

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        with _threads_lock:
            alive = [t for t in _request_threads if t.is_alive()]
        if not alive:
            return
        for t in alive:
            t.join(timeout=max(0.0, deadline - time.monotonic()))


def _write(obj: dict) -> None:
    line = json.dumps(obj, default=str) + "\n"
    with _write_lock:
        sys.stdout.write(line)
        sys.stdout.flush()


def dispatch(method: str, params: Any) -> Any:
    handler = METHODS.get(method)
    if handler is None:
        raise KeyError(f"unknown method: {method}")
    return handler(params)


def _run_request(req_id: Any, method: str, params: Any) -> None:
    job_id = (
        str(params.get("job_id"))
        if isinstance(params, dict) and params.get("job_id")
        else None
    )
    cancel_token = _cancel_var.set(threading.Event())
    if job_id:
        with _cancel_lock:
            _cancel_registry[job_id] = _cancel_var.get()
        _job_state(job_id, "running")
    try:
        result = dispatch(method, params)
        _write({"id": req_id, "result": result})
        _job_state(job_id, "completed")
    except JobCancelled:
        _write({"id": req_id, "error": "JobCancelled: cancelled by user"})
        _job_state(job_id, "cancelled")
    except Exception as exc:  # noqa: BLE001 — report all failures to caller
        log.error("method %s failed:\n%s", method, traceback.format_exc())
        _write({"id": req_id, "error": f"{type(exc).__name__}: {exc}"})
        _job_state(job_id, "failed")
    finally:
        _cancel_var.reset(cancel_token)
        if job_id:
            with _cancel_lock:
                _cancel_registry.pop(job_id, None)
        with _threads_lock:
            _request_threads.discard(threading.current_thread())


def handle_line(line: str) -> None:
    try:
        req = json.loads(line)
    except json.JSONDecodeError:
        log.warning("ignoring malformed request line")
        return
    req_id = req.get("id")
    method = req.get("method")
    if req_id is None or not isinstance(method, str):
        return
    # Each request runs on its own thread so long jobs (inference, downloads)
    # don't block the stdin loop; responses are correlated by id and may
    # arrive out of order.
    t = threading.Thread(
        target=_run_request,
        args=(req_id, method, req.get("params")),
        daemon=True,
    )
    with _threads_lock:
        _request_threads.add(t)
    t.start()


def main() -> None:
    logging.basicConfig(
        stream=sys.stderr,
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    emit("worker.ready", {"pid": os.getpid()})
    for line in sys.stdin:
        handle_line(line)


if __name__ == "__main__":
    main()
