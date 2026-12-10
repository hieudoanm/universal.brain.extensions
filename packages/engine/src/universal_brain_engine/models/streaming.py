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
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol, TypedDict

import numpy as np

if TYPE_CHECKING:
    from universal_brain_contract import StreamChunk, StreamConsumer

    from .stream import StreamWindower

_ADAPTERS = {
    "lsl": ("universal_brain_lsl", "LslSource"),
    "lsl-coord": ("universal_brain_lsl", "LslCoordinator"),
    "brainflow": ("universal_brain_brainflow", "BrainflowSource"),
    "openbci": ("universal_brain_openbci", "OpenBCISource"),
}

_lock = threading.Lock()

_DISCONTINUITY_POLICIES = {"discard_pending", "stop", "segment"}
_MAX_DISCONTINUITIES = 100


class _Source(Protocol):
    """Structural surface every acquisition adapter source must provide.

    Adapters are optional installs imported lazily, so this Protocol — not
    a concrete base class — is the contract the session registry relies on.
    """

    def start(self) -> None: ...
    def stop(self) -> None: ...

    def read_chunk(
        self, n_samples: int | None = None, timeout: float = 1.0
    ) -> StreamChunk | None: ...

    def consumer(self) -> StreamConsumer: ...


class _Discontinuity(TypedDict, total=False):
    """One recorded sequence-gap event (§2 provenance)."""

    first_sequence: int | None
    next_sequence: int | None
    dropped_samples: int
    contiguous: bool
    at: float
    discarded_pending_samples: int


@dataclass
class _Session:
    """Live acquisition session: source + incremental consumer + windower."""

    adapter: str
    source: _Source
    created_at: str
    windower: StreamWindower | None = None
    consumer: StreamConsumer | None = None
    stream_dropped: int = 0
    stream_pending_discards: int = 0
    discontinuities: list[_Discontinuity] = field(default_factory=list)


_sessions: dict[str, _Session] = {}


class StreamDiscontinuityError(RuntimeError):
    """Raised by ``stream.infer`` under ``on_discontinuity="stop"``."""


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


def _source_class(adapter: str) -> Callable[..., _Source]:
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
        _sessions[stream_id] = _Session(
            adapter=adapter,
            source=source,
            created_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        )
    return _info(stream_id)


def _session(stream_id: str) -> _Session:
    with _lock:
        sess = _sessions.get(stream_id)
    if sess is None:
        raise KeyError(f"no active stream '{stream_id}'")
    return sess


def _info(stream_id: str) -> dict[str, Any]:
    sess = _session(stream_id)
    src = sess.source
    return {
        "stream_id": stream_id,
        "adapter": sess.adapter,
        "state": getattr(src, "state", "unknown"),
        "sfreq": getattr(src, "sfreq", None),
        "n_channels": getattr(src, "n_channels", None),
        "channel_names": list(getattr(src, "channel_names", []) or []),
        "channel_types": list(getattr(src, "channel_types", []) or []),
        "channel_units": list(getattr(src, "channel_units", []) or []),
        "dropped_samples": getattr(src, "dropped_samples", 0),
        "last_error": getattr(src, "last_error", None),
        "created_at": sess.created_at,
    }


def state(stream_id: str) -> dict[str, Any]:
    """§11.4 status snapshot — the UI must show real adapter state, never
    assume acquisition is healthy."""
    info = _info(stream_id)
    sess = _session(stream_id)
    src = sess.source
    buf = getattr(src, "buffer", None)
    info["buffer"] = None
    if buf is not None:
        info["buffer"] = {
            "samples": getattr(buf, "size", None),
            "dropped": getattr(buf, "dropped", 0),
        }
    info["consumer_next_sequence"] = (
        sess.consumer.next_sequence if sess.consumer is not None else None
    )
    info["stream_dropped_samples"] = sess.stream_dropped
    info["discontinuities"] = [dict(d) for d in sess.discontinuities]
    info["discarded_pending_samples"] = sess.stream_pending_discards
    if sess.windower is not None:
        info["segment"] = sess.windower.segment
        info["epoch"] = sess.windower.epoch
        info["segment_reason"] = sess.windower.segment_reason
    else:
        info["segment"] = info["epoch"] = info["segment_reason"] = None
    return info


def _consumer(sess: _Session) -> StreamConsumer:
    """Lazily bind the session's incremental consumer to the source."""
    if sess.consumer is None:
        sess.consumer = sess.source.consumer()
    return sess.consumer


def _chunk_json(chunk: StreamChunk) -> dict[str, Any]:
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
            {
                "onset": e.onset,
                "duration": e.duration,
                "label": e.label,
                "id": e.id,
            }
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
    src = _session(stream_id).source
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
    sess.stream_dropped += read.dropped_samples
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
    on_discontinuity: str = "discard_pending",
) -> dict[str, Any]:
    """Pull stream chunks until a full window is available, then run
    ``infer_chunk`` (processor → encoder → pooled embedding).

    The windower persists per session so successive calls slide by
    ``window_s * (1 - overlap)``. Chunks come from the session's
    incremental consumer (``read_new``) — each sample reaches the
    windower exactly once, never reprocessed from overlapping snapshots.

    ``on_discontinuity`` governs reads that report dropped/non-contiguous
    samples (§2): ``"discard_pending"`` (default) drops only the incomplete
    buffered samples — pending *events* are kept, since they belong to the
    same continuing segment — and resumes in the same segment;
    ``"segment"`` does the same but starts a new provenance segment
    (``segment_reason="discontinuity"``); ``"stop"`` raises
    :class:`StreamDiscontinuityError`. Completed windows and their results
    are always preserved — no window ever spans a sequence gap. This is a
    different layer from the windower's ``gap_policy``, which governs
    timestamp holes *inside* the buffered samples; a sequence discontinuity
    is handled here regardless of ``gap_policy``.
    """
    if on_discontinuity not in _DISCONTINUITY_POLICIES:
        raise ValueError(
            f"on_discontinuity must be one of {sorted(_DISCONTINUITY_POLICIES)}"
        )
    from universal_brain_contract import StreamChunk

    from .catalogue import MODALITIES
    from .stream import StreamWindower, infer_chunk

    sess = _session(stream_id)
    src = sess.source
    sfreq = getattr(src, "sfreq", None)
    if not sfreq or sfreq <= 0:
        raise ValueError(
            f"stream '{stream_id}' has no usable sampling rate "
            f"(sfreq={sfreq}) — cannot place inference windows"
        )
    win_s = float(window_s or MODALITIES[device]["window_s"])

    windower = sess.windower
    if (
        windower is None
        or windower.window_s != win_s
        or windower.overlap != overlap
        or windower.gap_policy != gap_policy
    ):
        windower = StreamWindower(
            win_s, float(sfreq), overlap=overlap, gap_policy=gap_policy
        )
        sess.windower = windower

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
        sess.stream_dropped += read.dropped_samples
        if read.dropped_samples > 0 or not read.contiguous:
            # §2: a sequence gap means pending samples can never form a
            # valid window across it — handle per policy, never concatenate.
            disc = {
                "first_sequence": read.first_sequence,
                "next_sequence": read.next_sequence,
                "dropped_samples": read.dropped_samples,
                "contiguous": read.contiguous,
                "at": time.time(),
            }
            sess.discontinuities.append(disc)
            if len(sess.discontinuities) > _MAX_DISCONTINUITIES:
                del sess.discontinuities[
                    : len(sess.discontinuities) - _MAX_DISCONTINUITIES
                ]
            if on_discontinuity == "stop":
                raise StreamDiscontinuityError(
                    f"stream '{stream_id}' discontinuity at seq "
                    f"{read.first_sequence}: {read.dropped_samples} samples "
                    f"dropped (on_discontinuity='stop')"
                )
            discarded = windower.reset_pending(
                bump_segment=(on_discontinuity == "segment"),
                reason="discontinuity",
            )
            disc["discarded_pending_samples"] = discarded
            sess.stream_pending_discards += discarded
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
    meta = window.metadata or {}
    wts = window.timestamps
    return {
        "stream_id": stream_id,
        "pooled": np.asarray(result["pooled"]).reshape(-1).tolist(),
        "token_dim": result["token_dim"],
        "tokens_shape": list(np.asarray(result["tokens"]).shape),
        "device": device,
        "model_size": size,
        "window_duration_s": result["window_duration_s"],
        "latency": result["latency"],
        # §8: every emitted window is traceable to source, segment,
        # sequence range, timestamps, channels and event identities.
        "window": {
            "start_s": float(wts[0]) if wts is not None and wts.size else None,
            "end_s": (
                float(wts[-1]) + 1.0 / float(window.sampling_rate)
                if wts is not None and wts.size and window.sampling_rate
                else None
            ),
            "sampling_rate": window.sampling_rate,
            "n_samples": window.n_samples,
            "n_channels": window.n_channels,
            "source_id": window.source_id,
            "subject_id": window.subject_id,
            "session_id": window.session_id,
            "segment": meta.get("stream_segment"),
            "epoch": meta.get("stream_epoch"),
            "segment_reason": meta.get("segment_reason"),
            "seq_min": meta.get("seq_min"),
            "seq_max": meta.get("seq_max"),
            "timing_clean": meta.get("timing_clean"),
            "n_events": len(window.events),
            "event_ids": [getattr(e, "id", None) for e in window.events],
        },
        "discontinuities": len(sess.discontinuities),
        "windower": {
            "emitted_windows": windower.emitted_windows,
            "dropped_samples": windower.dropped_samples,
            "discarded_pending_samples": windower.discarded_pending_samples,
            "buffered_samples": windower.buffered_samples,
            "stream_dropped_samples": sess.stream_dropped,
            "segment": windower.segment,
            "epoch": windower.epoch,
            "segment_reason": windower.segment_reason,
            "metadata_changes": windower.metadata_changes,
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
        sess.source.stop()
    except Exception as exc:  # noqa: BLE001 — report, don't mask
        return {"disconnected": False, "reason": str(exc)}
    return {"disconnected": True, "stream_id": stream_id}


def disconnect_all() -> None:
    for sid in list(_sessions):
        disconnect(sid)
