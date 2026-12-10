"""Live acquisition sessions: adapter Source → StreamChunk → inference.

PROMPT.md §5/§6/§11.4 — the engine-side bridge between the hardware
adapters (``packages/adapters/*``, optional installs) and the worker
protocol. Adapters are *not* engine dependencies: they are imported lazily
so the engine works without them, and ``connect`` fails with a clear
install hint when the package is missing.

Session lifecycle::

    stream.connect(adapter="lsl", stream_name="...", ...) → {stream_id, ...}
    stream.read(stream_id)            → newest-window snapshot (non-consuming)
    stream.read_new(stream_id)        → incremental read, each sample once
    stream.state(stream_id)           → §11.4 status (state, sfreq, drops…)
    stream.infer(stream_id, size, device, …) → windower → infer_chunk
    stream.disconnect(stream_id)

Chunk JSON payloads carry ``data`` as nested lists — fine for UI polling
at a few Hz; large buffers should use ``samples`` to bound the read.
"""

from __future__ import annotations

import importlib
import importlib.util
import threading
import time
import uuid
from typing import Any

import numpy as np

_ADAPTERS = {
    "lsl": ("universal_brain_lsl", "LslSource"),
    "lsl-coord": ("universal_brain_lsl", "LslCoordinator"),
    "brainflow": ("universal_brain_brainflow", "BrainflowSource"),
    "openbci": ("universal_brain_openbci", "OpenBCISource"),
}

_sessions: dict[str, dict[str, Any]] = {}
_lock = threading.Lock()


def adapters() -> dict[str, Any]:
    """Which acquisition adapters are importable in this environment."""
    out = {}
    for name, (module, cls) in _ADAPTERS.items():
        spec = importlib.util.find_spec(module)
        out[name] = {
            "available": spec is not None,
            "module": module,
            "class": cls,
            "install": None if spec is not None else f"uv add {module}",
        }
    return {"adapters": out}


def _source_class(adapter: str):
    if adapter not in _ADAPTERS:
        raise ValueError(
            f"unknown adapter '{adapter}' (expected one of {sorted(_ADAPTERS)})"
        )
    module_name, cls_name = _ADAPTERS[adapter]
    if importlib.util.find_spec(module_name) is None:
        raise RuntimeError(
            f"adapter '{adapter}' is not installed — the engine does not "
            f"depend on hardware packages; install '{module_name}' into "
            "the engine environment first"
        )
    module = importlib.import_module(module_name)
    return getattr(module, cls_name)


def connect(adapter: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
    """Start an acquisition source. ``params`` are passed to the adapter
    constructor unchanged (stream_name/stream_type for lsl, board_id and
    transport kwargs for brainflow, board preset for openbci, plus
    max_buffer_s/buffer_s where supported)."""
    cls = _source_class(adapter)
    source = cls(**(params or {}))
    source.start()
    stream_id = f"{adapter}_{uuid.uuid4().hex[:8]}"
    with _lock:
        _sessions[stream_id] = {
            "adapter": adapter,
            "source": source,
            "windower": None,
            "consumer": None,
            "stream_dropped": 0,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }
    return _info(stream_id)


def _session(stream_id: str) -> dict[str, Any]:
    with _lock:
        sess = _sessions.get(stream_id)
    if sess is None:
        raise KeyError(f"no active stream '{stream_id}'")
    return sess


def _info(stream_id: str) -> dict[str, Any]:
    sess = _session(stream_id)
    src = sess["source"]
    return {
        "stream_id": stream_id,
        "adapter": sess["adapter"],
        "state": getattr(src, "state", "unknown"),
        "sfreq": getattr(src, "sfreq", None),
        "n_channels": getattr(src, "n_channels", None),
        "channel_names": list(getattr(src, "channel_names", []) or []),
        "channel_types": list(getattr(src, "channel_types", []) or []),
        "channel_units": list(getattr(src, "channel_units", []) or []),
        "dropped_samples": getattr(src, "dropped_samples", 0),
        "last_error": getattr(src, "last_error", None),
        "created_at": sess["created_at"],
    }


def state(stream_id: str) -> dict[str, Any]:
    """§11.4 status snapshot — the UI must show real adapter state, never
    assume acquisition is healthy."""
    info = _info(stream_id)
    sess = _session(stream_id)
    src = sess["source"]
    buf = getattr(src, "buffer", None)
    info["buffer"] = None
    if buf is not None:
        info["buffer"] = {
            "samples": getattr(buf, "size", None),
            "dropped": getattr(buf, "dropped", 0),
        }
    consumer = sess.get("consumer")
    info["consumer_next_sequence"] = (
        consumer.next_sequence if consumer is not None else None
    )
    info["stream_dropped_samples"] = sess.get("stream_dropped", 0)
    return info


def _consumer(sess: dict[str, Any]):
    """Lazily bind the session's incremental consumer to the source."""
    consumer = sess.get("consumer")
    if consumer is None:
        consumer = sess["source"].consumer()
        sess["consumer"] = consumer
    return consumer


def _chunk_json(chunk) -> dict[str, Any]:
    """StreamChunk → JSON-safe dict (arrays become lists)."""
    return {
        "data": np.asarray(chunk.data, dtype=np.float32).tolist(),
        "timestamps": (
            None if chunk.timestamps is None else [float(t) for t in chunk.timestamps]
        ),
        "sampling_rate": chunk.sampling_rate,
        "channel_names": list(chunk.channel_names),
        "channel_types": list(chunk.channel_types),
        "units": [None if u is None else str(u) for u in chunk.units],
        "events": [
            {"onset": e.onset, "duration": e.duration, "label": e.label}
            for e in chunk.events
        ],
        "source_id": chunk.source_id,
        "subject_id": chunk.subject_id,
        "session_id": chunk.session_id,
        "metadata": dict(chunk.metadata),
        "duration_s": chunk.duration_s,
        "n_channels": chunk.n_channels,
        "n_samples": chunk.n_samples,
    }


def read(stream_id: str, samples: int | None = None, timeout: float = 1.0):
    """Read the newest chunk; ``samples`` bounds the window length.

    Snapshot semantics — non-consuming; safe for monitoring. For
    inference use ``read_new`` (or ``infer``) so samples are not
    reprocessed."""
    src = _session(stream_id)["source"]
    chunk = src.read_chunk(samples, timeout=timeout)
    if chunk is None:
        return {"chunk": None, "state": state(stream_id)}
    return {"chunk": _chunk_json(chunk), "state": state(stream_id)}


def read_new(stream_id: str, samples: int | None = None, timeout: float = 1.0):
    """Incremental read — returns only samples this stream's consumer has
    not seen before (Reliable Streaming M1).

    First call delivers the retained backlog; later calls continue exactly
    where the last stopped. ``dropped_samples``/``contiguous`` report
    buffer-overflow gaps honestly. Independent of ``stream.read`` —
    monitoring snapshots do not consume the inference cursor.
    """
    sess = _session(stream_id)
    consumer = _consumer(sess)
    read = consumer.read_new(
        n_samples=None if samples is None else int(samples),
        timeout=float(timeout),
    )
    if read is None:
        return {"read": None, "state": state(stream_id)}
    sess["stream_dropped"] = sess.get("stream_dropped", 0) + read.dropped_samples
    return {
        "read": {
            "first_sequence": read.first_sequence,
            "next_sequence": read.next_sequence,
            "dropped_samples": read.dropped_samples,
            "contiguous": read.contiguous,
            "chunk": _chunk_json(read.chunk),
        },
        "state": state(stream_id),
    }


def infer(
    stream_id: str,
    size: str,
    device: str,
    *,
    window_s: float | None = None,
    overlap: float = 0.0,
    max_wait_s: float = 30.0,
    gap_policy: str = "split",
) -> dict[str, Any]:
    """Pull stream chunks until a full window is available, then run
    ``infer_chunk`` (processor → encoder → pooled embedding).

    The windower persists per session so successive calls slide by
    ``window_s * (1 - overlap)``. Chunks come from the session's
    incremental consumer (``read_new``) — each sample reaches the
    windower exactly once, never reprocessed from overlapping snapshots.
    Returns pooled embedding as a flat list plus the §6.4 latency
    breakdown — token tensors stay in-process.
    """
    from universal_brain_contract import StreamChunk

    from .catalogue import MODALITIES
    from .stream import StreamWindower, infer_chunk

    sess = _session(stream_id)
    src = sess["source"]
    sfreq = getattr(src, "sfreq", None)
    if not sfreq or sfreq <= 0:
        raise ValueError(
            f"stream '{stream_id}' has no usable sampling rate "
            f"(sfreq={sfreq}) — cannot place inference windows"
        )
    win_s = float(window_s or MODALITIES[device]["window_s"])

    windower = sess.get("windower")
    if (
        windower is None
        or windower.window_s != win_s
        or windower.overlap != overlap
        or windower.gap_policy != gap_policy
    ):
        windower = StreamWindower(
            win_s, float(sfreq), overlap=overlap, gap_policy=gap_policy
        )
        sess["windower"] = windower

    consumer = _consumer(sess)
    deadline = time.monotonic() + max_wait_s
    window = None
    while window is None:
        read = consumer.read_new(timeout=0.5)
        if read is None:
            if time.monotonic() > deadline:
                raise TimeoutError(
                    f"no complete {win_s}s window within {max_wait_s}s "
                    f"(buffered={windower.buffered_samples} samples, "
                    f"dropped={windower.dropped_samples})"
                )
            continue
        sess["stream_dropped"] = sess.get("stream_dropped", 0) + read.dropped_samples
        chunk = read.chunk
        if not isinstance(chunk, StreamChunk):
            # be liberal with foreign chunk-likes
            chunk = StreamChunk(
                data=np.asarray(chunk[0] if isinstance(chunk, tuple) else chunk),
                sampling_rate=float(sfreq),
            )
        windows = windower.push(chunk)
        if windows:
            window = windows[-1]

    result = infer_chunk(window, size, device, duration=win_s)
    return {
        "stream_id": stream_id,
        "pooled": np.asarray(result["pooled"]).reshape(-1).tolist(),
        "token_dim": result["token_dim"],
        "tokens_shape": list(np.asarray(result["tokens"]).shape),
        "device": device,
        "model_size": size,
        "window_duration_s": result["window_duration_s"],
        "latency": result["latency"],
        "windower": {
            "emitted_windows": windower.emitted_windows,
            "dropped_samples": windower.dropped_samples,
            "buffered_samples": windower.buffered_samples,
            "stream_dropped_samples": sess.get("stream_dropped", 0),
            "mode": windower.resolved_mode,
            "rejected_windows": windower.rejected_windows,
            "timing_anomalies": windower.timing_anomalies,
        },
        "adapter": _info(stream_id),
    }


def disconnect(stream_id: str) -> dict[str, Any]:
    """Stop the source and drop the session (idempotent)."""
    with _lock:
        sess = _sessions.pop(stream_id, None)
    if sess is None:
        return {"disconnected": False, "reason": "unknown stream_id"}
    try:
        sess["source"].stop()
    except Exception as exc:  # noqa: BLE001 — report, don't mask
        return {"disconnected": False, "reason": str(exc)}
    return {"disconnected": True, "stream_id": stream_id}


def disconnect_all() -> None:
    for sid in list(_sessions):
        disconnect(sid)
