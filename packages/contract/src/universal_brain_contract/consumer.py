"""Per-consumer incremental readers over a ``RingBuffer``.

Reliable Streaming v1 / M1 — the missing half of the read API:

- ``source.read()`` / ``source.read_chunk()`` → *snapshot* of the newest
  samples; non-consuming; right for monitoring and plots.
- ``source.consumer().read_new()`` → *only samples this consumer has not
  seen before*; right for inference pipelines that must not reprocess
  overlapping windows.

``StreamConsumer`` is source-agnostic: the adapter supplies a
``buffer_fn`` (current ``RingBuffer`` or ``None``) and a ``meta_fn``
(StreamChunk metadata evaluated per read — sfreq can be estimated live).

Restart semantics: if ``buffer_fn`` returns a *different* buffer object
(source restarted) or the buffer's generation changed (``clear()``),
``read_new`` raises :class:`StreamResetError` — create a new consumer.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

from . import StreamChunk, StreamRead
from .buffer import RingBuffer, StreamResetError


class StreamConsumer:
    """Independent incremental reader; safe to outlive buffer refills."""

    def __init__(
        self,
        buffer_fn: Callable[[], RingBuffer | None],
        meta_fn: Callable[[], dict[str, Any]],
        events_fn: Callable[[Any], list] | None = None,
    ) -> None:
        self._buffer_fn = buffer_fn
        self._meta_fn = meta_fn
        # events_fn(cursor_read) -> list[Event]; evaluated per read so
        # events can be filtered to the read's time span (LSL markers)
        self._events_fn = events_fn
        self._buf: RingBuffer | None = None
        self._cursor = None

    def _bind(self):
        """Resolve the current buffer and cursor, enforcing restart checks."""
        buf = self._buffer_fn()
        if buf is None:
            return None
        if self._buf is not None and buf is not self._buf:
            raise StreamResetError(
                "acquisition source restarted — create a new consumer"
            )
        if self._buf is None:
            self._buf = buf
            self._cursor = buf.new_cursor()
        return self._cursor

    def read_new(
        self, n_samples: int | None = None, timeout: float = 1.0
    ) -> StreamRead | None:
        """Return only samples not previously delivered to this consumer.

        First call delivers the full retained backlog; subsequent calls
        continue exactly where the last one stopped. Returns ``None`` when
        no new samples arrive within ``timeout``. ``n_samples`` caps the
        chunk length (oldest-first); ``None`` returns everything new.
        """
        deadline = time.monotonic() + timeout
        while True:
            cursor = self._bind()
            read = cursor.read_new(n_samples) if cursor is not None else None
            if read is not None:
                return self._wrap(read)
            if time.monotonic() >= deadline:
                return None
            time.sleep(0.005)

    @property
    def next_sequence(self) -> int | None:
        """Sequence number the next ``read_new`` will deliver, if bound."""
        return self._cursor.next_sequence if self._cursor is not None else None

    def _wrap(self, read) -> StreamRead:
        meta = self._meta_fn()
        chunk = StreamChunk(
            data=read.data,
            timestamps=read.timestamps,
            sampling_rate=meta.get("sampling_rate"),
            channel_names=list(meta.get("channel_names") or []),
            channel_types=list(meta.get("channel_types") or []),
            units=list(meta.get("units") or []),
            events=(list(self._events_fn(read)) if self._events_fn is not None else []),
            source_id=str(meta.get("source_id") or ""),
            subject_id=meta.get("subject_id"),
            session_id=meta.get("session_id"),
            metadata=dict(meta.get("metadata") or {}),
        )
        # keep sequence provenance on the chunk itself so downstream
        # windowing can report per-window sequence ranges (§8)
        chunk.first_sequence = read.first_sequence
        chunk.next_sequence = read.next_sequence
        return StreamRead(
            chunk=chunk,
            first_sequence=read.first_sequence,
            next_sequence=read.next_sequence,
            dropped_samples=read.dropped_samples,
            contiguous=read.contiguous,
        )
