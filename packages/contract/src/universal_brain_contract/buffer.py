"""Bounded thread-safe ring buffer shared by acquisition adapters.

Replaces per-adapter list-of-chunks buffering (PROMPT.md §5.4): predictable
memory, efficient newest-window reads, explicit overflow accounting and one
eviction policy for every ``Source``.

Eviction policy, in priority order:

1. **Time-based** — when appended chunks carry timestamps and
   ``max_seconds`` is set, samples older than ``now - max_seconds`` are
   dropped. Correct for irregular-rate streams and unknown nominal rates.
2. **Sample-cap** — ``max_samples`` bounds total buffered samples.
3. **Chunk-count fallback** — ``max_chunks`` (default 512) bounds memory
   when no timing or rate information exists at all.

``newest()`` is non-consuming: the window stays buffered for subsequent
reads (documented ``read()`` semantics across all adapters).
"""

from __future__ import annotations

import threading
from collections import deque

import numpy as np

_MAX_CHUNKS_FALLBACK = 512


class RingBuffer:
    """FIFO of ``(channels, samples)`` chunks with bounded retention."""

    def __init__(
        self,
        max_samples: int | None = None,
        max_seconds: float | None = None,
        max_chunks: int = _MAX_CHUNKS_FALLBACK,
    ) -> None:
        self._max_samples = max_samples
        self._max_seconds = max_seconds
        self._max_chunks = int(max_chunks)
        self._chunks: deque[tuple[np.ndarray, np.ndarray | None]] = deque()
        self._size = 0
        self._dropped = 0
        self._lock = threading.Lock()

    # -- writes ---------------------------------------------------------

    def append(self, data: np.ndarray, timestamps: np.ndarray | None = None) -> None:
        """Append a ``(channels, samples)`` chunk; evicts to stay bounded."""
        arr = np.asarray(data)
        if arr.ndim == 1:
            arr = arr[None, :]
        ts = None
        if timestamps is not None:
            ts = np.asarray(timestamps, dtype=np.float64)
            if ts.size != arr.shape[1]:
                ts = None  # mismatched timing is worse than none
        with self._lock:
            self._chunks.append((arr, ts))
            self._size += arr.shape[1]
            self._evict()

    # -- reads ----------------------------------------------------------

    def newest(
        self, n_samples: int | None = None
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        """Return ``(data, timestamps)`` for the newest window — non-consuming.

        ``timestamps`` is ``None`` unless *every* retained chunk carries
        timing (mixed streams degrade to data-only rather than misalign).
        """
        with self._lock:
            if not self._chunks:
                return None, None
            data = (
                self._chunks[0][0]
                if len(self._chunks) == 1
                else np.concatenate([c[0] for c in self._chunks], axis=1)
            )
            ts = None
            if all(c[1] is not None for c in self._chunks):
                ts = (
                    self._chunks[0][1]
                    if len(self._chunks) == 1
                    else np.concatenate([c[1] for c in self._chunks])
                )
        if n_samples:
            need = int(n_samples)
            data = data[:, -need:]
            if ts is not None:
                ts = ts[-need:]
        return data, ts

    # -- stats ----------------------------------------------------------

    @property
    def size(self) -> int:
        """Total buffered samples across all channels."""
        with self._lock:
            return self._size

    @property
    def n_chunks(self) -> int:
        with self._lock:
            return len(self._chunks)

    @property
    def dropped(self) -> int:
        """Cumulative samples discarded by eviction."""
        with self._lock:
            return self._dropped

    def last_timestamps(self) -> np.ndarray | None:
        """Timestamps of the newest chunk, or None if untimed/empty."""
        with self._lock:
            if not self._chunks:
                return None
            return self._chunks[-1][1]

    def clear(self) -> None:
        with self._lock:
            self._chunks.clear()
            self._size = 0

    # -- internals ------------------------------------------------------

    def _evict(self) -> None:
        # Time-based: newest timestamp is the reference clock.
        if self._max_seconds is not None and self._chunks[-1][1] is not None:
            newest = float(self._chunks[-1][1][-1])
            horizon = newest - self._max_seconds
            while (
                len(self._chunks) > 1
                and self._chunks[0][1] is not None
                and float(self._chunks[0][1][-1]) < horizon
            ):
                self._drop_chunk()
            first = self._chunks[0]
            if first[1] is not None:
                keep_from = int(np.searchsorted(first[1], horizon, side="left"))
                if 0 < keep_from < first[0].shape[1]:
                    self._chunks[0] = (first[0][:, keep_from:], first[1][keep_from:])
                    self._size -= keep_from
                    self._dropped += keep_from
            return

        # Sample-cap fallback (also used when max_seconds is unset).
        if self._max_samples is not None:
            while self._size > self._max_samples and self._chunks:
                excess = self._size - self._max_samples
                first = self._chunks[0][0]
                if first.shape[1] <= excess:
                    self._drop_chunk()
                else:
                    data, ts = self._chunks[0]
                    self._chunks[0] = (
                        data[:, excess:],
                        ts[excess:] if ts is not None else None,
                    )
                    self._size -= excess
                    self._dropped += excess
        else:
            while len(self._chunks) > self._max_chunks:
                self._drop_chunk()

    def _drop_chunk(self) -> None:
        dropped = self._chunks.popleft()
        self._size -= dropped[0].shape[1]
        self._dropped += dropped[0].shape[1]
