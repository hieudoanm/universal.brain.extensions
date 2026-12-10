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

Reads come in two flavours (Reliable Streaming v1 / M1):

- ``newest()`` — non-consuming snapshot of the most recent samples
  (monitoring, plots, dashboards).
- ``new_cursor().read_new()`` — per-consumer incremental read: each
  cursor tracks the next sequence number it owes its consumer, so
  repeated reads never redeliver samples. Evicted-ahead cursors get an
  explicit ``dropped_samples`` gap report instead of a silently
  continuous-looking signal.

Every appended sample carries a sequence number (``0, 1, 2, …`` since
the buffer was created). ``clear()`` resets the sequence space and bumps
``generation``; cursors bound to the old generation raise
``StreamResetError`` — callers must create a fresh consumer after a
source restart.
"""

from __future__ import annotations

import threading
from collections import deque
from dataclasses import dataclass

import numpy as np

_MAX_CHUNKS_FALLBACK = 512


class StreamResetError(RuntimeError):
    """The buffer was cleared/restarted; existing cursors are invalid."""


@dataclass
class CursorRead:
    """One incremental read result — raw arrays plus sequence bookkeeping."""

    data: np.ndarray
    timestamps: np.ndarray | None
    first_sequence: int
    next_sequence: int
    dropped_samples: int
    contiguous: bool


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
        # entries: (data, timestamps, start_sequence)
        self._chunks: deque[tuple[np.ndarray, np.ndarray | None, int]] = deque()
        self._size = 0
        self._dropped = 0
        self._next_seq = 0
        self._generation = 0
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
            self._chunks.append((arr, ts, self._next_seq))
            self._next_seq += arr.shape[1]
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

    def new_cursor(self) -> _Cursor:
        """Create an independent incremental reader over this buffer."""
        return _Cursor(self)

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

    @property
    def generation(self) -> int:
        """Incremented by ``clear()`` — cursors check it for restarts."""
        with self._lock:
            return self._generation

    @property
    def next_sequence(self) -> int:
        """Sequence number the *next* appended sample will receive."""
        with self._lock:
            return self._next_seq

    def oldest_sequence(self) -> int:
        """Sequence number of the oldest retained sample (``next_sequence``
        when the buffer is empty)."""
        with self._lock:
            if not self._chunks:
                return self._next_seq
            return self._chunks[0][2]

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
            self._next_seq = 0
            self._generation += 1

    # -- internals ------------------------------------------------------

    def _read_from(self, start_seq: int, n_samples: int | None) -> CursorRead | None:
        """Collect up to ``n_samples`` starting at ``start_seq`` (caller holds lock)."""
        if not self._chunks:
            return None
        oldest = self._chunks[0][2]
        head = self._next_seq  # one past the newest sample
        if start_seq < oldest:
            # Cursor fell behind eviction — report the gap, don't fabricate.
            dropped = oldest - start_seq
            start_seq = oldest
            contiguous = False
        else:
            dropped = 0
            contiguous = True
        if start_seq >= head:
            return None
        want = (
            head - start_seq
            if n_samples is None
            else min(int(n_samples), head - start_seq)
        )

        parts_d, parts_t = [], []
        have_ts = True
        taken = 0
        for data, ts, seq0 in self._chunks:
            if taken >= want:
                break
            seq1 = seq0 + data.shape[1]
            lo = max(start_seq, seq0)
            hi = min(seq1, start_seq + want)
            if hi <= lo:
                continue
            off = lo - seq0
            count = hi - lo
            parts_d.append(data[:, off : off + count])
            if ts is None:
                have_ts = False
            else:
                parts_t.append(ts[off : off + count])
            taken += count
        if not parts_d:
            return None
        out_data = parts_d[0] if len(parts_d) == 1 else np.concatenate(parts_d, axis=1)
        out_ts = (
            (parts_t[0] if len(parts_t) == 1 else np.concatenate(parts_t))
            if have_ts and len(parts_t) == len(parts_d)
            else None
        )
        return CursorRead(
            data=out_data,
            timestamps=out_ts,
            first_sequence=start_seq,
            next_sequence=start_seq + taken,
            dropped_samples=dropped,
            contiguous=contiguous,
        )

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
                    self._chunks[0] = (
                        first[0][:, keep_from:],
                        first[1][keep_from:],
                        first[2] + keep_from,
                    )
                    self._size -= keep_from
                    self._dropped += keep_from

        # Hard caps — ALWAYS enforced, independent of timestamp availability
        # (§5). Time-based eviction above is an additional constraint, never
        # a bypass: untimed chunks and oversized timed retention still obey
        # the sample/chunk limits, and cursors see the loss via sequence gaps.
        if self._max_samples is not None:
            while self._size > self._max_samples and self._chunks:
                excess = self._size - self._max_samples
                first = self._chunks[0]
                if first[0].shape[1] <= excess:
                    self._drop_chunk()
                else:
                    data, ts, seq0 = self._chunks[0]
                    self._chunks[0] = (
                        data[:, excess:],
                        ts[excess:] if ts is not None else None,
                        seq0 + excess,
                    )
                    self._size -= excess
                    self._dropped += excess
        while len(self._chunks) > self._max_chunks:
            self._drop_chunk()

    def _drop_chunk(self) -> None:
        dropped = self._chunks.popleft()
        self._size -= dropped[0].shape[1]
        self._dropped += dropped[0].shape[1]


class _Cursor:
    """Per-consumer incremental read position over a RingBuffer.

    One cursor per consumer; not internally locked beyond the buffer's own
    lock. ``read_new`` is non-blocking — ``StreamConsumer`` in
    ``consumer.py`` adds the timeout loop and ``StreamChunk`` wrapping.
    """

    def __init__(self, buf: RingBuffer) -> None:
        self._buf = buf
        self._next: int | None = None  # next sequence this consumer expects
        self._gen = buf.generation

    @property
    def next_sequence(self) -> int | None:
        """Sequence number the next ``read_new`` will deliver, if bound."""
        return self._next

    def read_new(self, n_samples: int | None = None) -> CursorRead | None:
        """Return samples not yet delivered to *this* consumer, or None.

        The first call starts at the oldest retained sample (full backlog),
        then advances exactly ``taken`` samples per call — every sample is
        delivered at most once per cursor. If the consumer fell behind
        eviction, the gap is reported via ``dropped_samples`` /
        ``contiguous=False`` rather than silently bridged.
        """
        buf = self._buf
        with buf._lock:
            if buf._generation != self._gen:
                raise StreamResetError(
                    "buffer was cleared/restarted — create a new consumer"
                )
            if self._next is None:
                # inline oldest_sequence(): _lock is non-reentrant
                self._next = buf._chunks[0][2] if buf._chunks else buf._next_seq
            read = buf._read_from(self._next, n_samples)
            if read is not None:
                self._next = read.next_sequence
            return read
