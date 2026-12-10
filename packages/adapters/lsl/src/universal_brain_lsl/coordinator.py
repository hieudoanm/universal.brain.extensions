"""LSL coordinator — signal + marker (+auxiliary) streams as one source.

Reliable Streaming M4 / PROMPT §4. LSL ships signal and marker streams
separately; this coordinator subscribes to both, puts every timestamp on
the *local* clock (``inlet.time_correction()`` per stream — the streams
are never assumed to share a clock domain), converts marker samples into
:class:`~universal_brain_contract.Event` objects, and attaches the events
whose onset falls inside each signal chunk's time span.

    from universal_brain_lsl import LslCoordinator

    coord = LslCoordinator(signal_name="OpenBCI_GUI", marker_name="Markers")
    coord.start()
    chunk = coord.read_chunk(256)   # StreamChunk with .events populated
    for win in coord.consumer().read_new().chunk.events: ...
    coord.stop()

The coordinator exposes the same ``Source`` surface as ``LslSource``
(``start``/``stop``/``read``/``read_chunk``/``consumer``/``state``/
``sfreq``/channel metadata), so ``stream.connect(adapter="lsl-coord")``
and the inference windower work unchanged — window events then flow into
``StreamWindower`` window assignment (M3) automatically.

Marker streams are consumed incrementally on the pump thread; events that
arrive before the signal chunk covering them stay pending until their
time arrives, and events older than the buffer horizon are dropped.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from contextlib import suppress
from typing import Any, Self

import numpy as np
import pylsl
from universal_brain_contract import Event, RingBuffer, StreamChunk
from universal_brain_contract.consumer import StreamConsumer

from .source import LslSource

DEFAULT_BUFFER_S = 30.0


def _decode_marker(sample: Any) -> str:
    """LSL marker payload → label string (str or bytes)."""
    if isinstance(sample, (bytes, bytearray)):
        return bytes(sample).decode("utf-8", "replace")
    return str(sample)


class LslCoordinator:
    """One Source-interface façade over signal + marker LSL streams."""

    def __init__(
        self,
        signal_name: str | None = None,
        signal_type: str = "EEG",
        *,
        marker_name: str | None = None,
        marker_type: str = "Markers",
        max_buffer_s: float = DEFAULT_BUFFER_S,
        resolve_timeout: float = 5.0,
        aux: dict[str, LslSource] | None = None,
        **signal_kwargs: Any,
    ) -> None:
        self.signal_name = signal_name
        self.signal_type = signal_type
        self.marker_name = marker_name
        self.marker_type = marker_type
        self.max_buffer_s = float(max_buffer_s)
        self.resolve_timeout = float(resolve_timeout)
        self.aux = dict(aux or {})

        self._signal = LslSource(
            stream_name=signal_name,
            stream_type=signal_type,
            max_buffer_s=max_buffer_s,
            resolve_timeout=resolve_timeout,
            **signal_kwargs,
        )
        self._marker_inlet: pylsl.StreamInlet | None = None
        self._marker_offset = 0.0
        self._buf = RingBuffer(max_seconds=max_buffer_s)
        self._events: deque[Event] = deque()  # local-clock onsets
        self._events_lock = threading.Lock()  # pump writes, readers snapshot
        self._event_seq = 0  # stable per-session event ids
        self._marker_error: Exception | None = None
        self._marker_retry_at = 0.0
        # §F epoch/reconnect state: signal timestamps and marker onsets share
        # the local clock, but a signal clock reset makes old-epoch onsets
        # ambiguous — they are dropped, never re-attached to the new epoch.
        self._cur_ts_high = float("-inf")  # max local ts of current epoch
        self._ts_watermark = float("-inf")  # max local ts ever seen
        self._epoch_resets = 0
        self._marker_old_max = float("-inf")  # max onset ever delivered
        self._marker_backlog = False  # draining replayed markers post-reconnect
        self._marker_seen: deque[tuple[float, str]] = deque()
        self._marker_seen_set: set[tuple[float, str]] = set()
        self._running = False
        self._state = "idle"
        self._error: Exception | None = None
        self._thread: threading.Thread | None = None
        self._signal_consumer: StreamConsumer | None = None

    # -- metadata (delegated to the signal source) -------------------------

    @property
    def sfreq(self) -> float:
        return self._signal.sfreq

    @property
    def n_channels(self) -> int:
        return self._signal.n_channels

    @property
    def channel_names(self) -> list[str]:
        return self._signal.channel_names

    @property
    def channel_types(self) -> list[str]:
        return self._signal.channel_types

    @property
    def channel_units(self) -> list[str | None]:
        return self._signal.channel_units

    @property
    def dropped_samples(self) -> int:
        return self._buf.dropped

    @property
    def buffer(self) -> RingBuffer | None:
        return self._buf if self._state != "idle" else None

    @property
    def state(self) -> str:
        return self._state

    @property
    def last_error(self) -> Exception | None:
        return self._error

    @property
    def n_events(self) -> int:
        """Marker events currently retained (within the buffer horizon)."""
        with self._events_lock:
            return len(self._events)

    @property
    def marker_error(self) -> Exception | None:
        """Last marker-stream failure; ``None`` when markers are healthy."""
        return self._marker_error

    @property
    def degraded(self) -> bool:
        """Signal is running but the optional marker stream is not."""
        return self._state == "running" and self._marker_error is not None

    @property
    def epoch_resets(self) -> int:
        """Signal clock resets detected — each drops ambiguous old-epoch
        marker events rather than risking cross-epoch attachment (§F)."""
        return self._epoch_resets

    # -- lifecycle ---------------------------------------------------------

    def start(self) -> None:
        """Start signal + markers + pump. Idempotent — a second call is a
        no-op while running (or after a clean stop it restarts)."""
        if self._state == "running":
            return
        self._signal.start()
        self._open_markers()
        for aux_src in self.aux.values():
            aux_src.start()
        self._signal_consumer = self._signal.consumer()
        self._running = True
        self._state = "running"
        self._thread = threading.Thread(
            target=self._pump, daemon=True, name="lsl-coordinator"
        )
        self._thread.start()

    def _open_markers(self, resolve_timeout: float | None = None) -> None:
        """Resolve + open the marker inlet; absent markers are not fatal."""
        infos = pylsl.resolve_streams(
            name=self.marker_name,
            type=self.marker_type,
            timeout=self.resolve_timeout
            if resolve_timeout is None
            else resolve_timeout,
        )
        if not infos:
            self._marker_inlet = None
            return
        inlet = pylsl.StreamInlet(infos[0], max_buflen=0, max_chunklen=0)
        inlet.open_stream()
        self._marker_inlet = inlet
        self._marker_error = None
        # a re-opened inlet replays its buffered backlog — markers at or
        # below the highest onset already delivered are duplicates (§F)
        self._marker_backlog = self._marker_old_max > float("-inf")
        self._refresh_marker_offset()

    def _refresh_marker_offset(self) -> None:
        """Re-read the marker clock correction (LSL offsets drift)."""
        if self._marker_inlet is None:
            return
        with suppress(Exception):  # keep the last known offset on failure
            self._marker_offset = float(self._marker_inlet.time_correction())

    def stop(self) -> None:
        """Stop pump, markers, signal and aux sources. Idempotent."""
        if self._state == "stopped":
            return
        self._running = False
        if self._state == "running":
            self._state = "stopped"
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        if self._marker_inlet is not None:
            try:
                self._marker_inlet.close_stream()
            except Exception as exc:  # noqa: BLE001 - best-effort close
                self._error = exc
            self._marker_inlet = None
        try:
            self._signal.stop()
        finally:
            for aux_src in self.aux.values():
                try:
                    aux_src.stop()
                except Exception as exc:  # noqa: BLE001 - best-effort stop
                    self._error = exc

    def __enter__(self) -> Self:
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.stop()

    # -- streaming ---------------------------------------------------------

    def read(
        self, n_samples: int | None = None, timeout: float = 1.0
    ) -> np.ndarray | None:
        buf = self._buf
        need = int(n_samples) if n_samples else 1
        deadline = time.monotonic() + timeout
        while buf.size < need and time.monotonic() < deadline and self._running:
            time.sleep(0.005)
        data, _ts = buf.newest(n_samples)
        return data

    def read_chunk(
        self, n_samples: int | None = None, timeout: float = 1.0
    ) -> StreamChunk | None:
        """Newest signal window as a StreamChunk with marker events attached.

        ``events`` are the retained marker events whose onset lies inside
        the returned window's time span (local clock). Snapshot semantics —
        non-consuming; use ``consumer().read_new()`` for inference.
        """
        buf = self._buf
        need = int(n_samples) if n_samples else 1
        deadline = time.monotonic() + timeout
        while buf.size < need and time.monotonic() < deadline and self._running:
            time.sleep(0.005)
        data, ts = buf.newest(n_samples)
        if data is None:
            return None
        return StreamChunk(
            data=data,
            timestamps=ts,
            sampling_rate=self.sfreq or None,
            channel_names=self.channel_names,
            channel_types=self.channel_types,
            units=self.channel_units,
            events=self._events_in(*self._span(ts)) if ts is not None else [],
            source_id=self.signal_name or "lsl-coord",
            metadata={
                "coordinator": True,
                "marker_stream": self.marker_name,
                "signal_clock_offset": self._signal.clock_offset,
                "marker_clock_offset": self._marker_offset,
                "epoch_resets": self._epoch_resets,
            },
        )

    def consumer(self) -> StreamConsumer:
        """Incremental reader; chunks carry ``events`` filtered to each
        read's time span via the consumer's ``events_fn``."""
        return StreamConsumer(
            buffer_fn=lambda: self._buf,
            meta_fn=self._meta,
            events_fn=self._events_for_read,
        )

    def _meta(self) -> dict[str, Any]:
        return {
            "sampling_rate": self.sfreq or None,
            "channel_names": self.channel_names,
            "channel_types": self.channel_types,
            "units": self.channel_units,
            "source_id": self.signal_name or "lsl-coord",
            "metadata": {
                "coordinator": True,
                "marker_stream": self.marker_name,
                "signal_clock_offset": self._signal.clock_offset,
                "marker_clock_offset": self._marker_offset,
                "epoch_resets": self._epoch_resets,
            },
        }

    def _span(self, ts: np.ndarray) -> tuple[float, float]:
        """Half-open coverage ``[first_ts, last_ts + dt)`` of a chunk.

        Adjacent reads tile the stream exactly: an event on a boundary
        belongs to the interval that starts there, never both (§4).
        """
        t0 = float(ts[0])
        if ts.size > 1:
            dt = float(np.median(np.diff(ts)))
        else:
            dt = 0.0
        if not np.isfinite(dt) or dt <= 0:
            dt = 1.0 / self.sfreq if self.sfreq and self.sfreq > 0 else 0.0
        return t0, float(ts[-1]) + dt

    def _events_for_read(self, read) -> list[Event]:
        """Events inside a CursorRead's half-open time coverage."""
        ts = read.timestamps
        if ts is None or ts.size == 0:
            return []
        return self._events_in(*self._span(ts))

    def _events_in(self, t0: float, t1: float) -> list[Event]:
        """Events with ``t0 <= onset < t1`` — deterministic, no boundary dup."""
        with self._events_lock:
            snapshot = list(self._events)
        return [e for e in snapshot if t0 <= e.onset < t1]

    # -- pump ---------------------------------------------------------------

    def _pump(self) -> None:
        consumer = self._signal_consumer
        try:
            while self._running:
                self._service_markers()
                if consumer is None:
                    break
                read = consumer.read_new(timeout=0.2)
                if read is None:
                    continue
                self._push_signal(read)
        except Exception as exc:  # noqa: BLE001 — surfaced via last_error
            self._error = exc
            self._state = "error"

    def _service_markers(self) -> None:
        """Drain markers when healthy; degrade + retry on failure (§4).

        A marker-stream failure must never take signal acquisition down —
        the coordinator keeps streaming and reports ``degraded``/``marker_error``.
        """
        inlet = self._marker_inlet
        if inlet is None:
            # markers are optional — retry resolution on a slow cadence so
            # a late-appearing or reconnected marker stream is picked up
            # without stalling the signal pump (short resolve timeout).
            if self.marker_name and time.monotonic() >= self._marker_retry_at:
                self._marker_retry_at = time.monotonic() + 5.0
                try:
                    self._open_markers(resolve_timeout=1.0)
                except Exception as exc:  # noqa: BLE001
                    self._marker_error = exc
            return
        self._refresh_marker_offset()
        try:
            got = inlet.pull_chunk(timeout=0.0, max_samples=1024)
        except Exception as exc:  # noqa: BLE001 — degrade, don't die
            self._marker_error = exc
            with suppress(Exception):  # best-effort close
                inlet.close_stream()
            self._marker_inlet = None
            self._marker_retry_at = time.monotonic() + 5.0
            return
        if not got or got[0] is None:
            return
        samples, timestamps = got
        if timestamps is None:
            return
        ts_arr = np.asarray(timestamps, dtype=np.float64) + self._marker_offset
        flat_samples = np.asarray(samples, dtype=object).reshape(-1)
        with self._events_lock:
            for label, onset in zip(flat_samples, ts_arr, strict=False):
                onset_f = float(onset)
                label_s = _decode_marker(label)
                key = (round(onset_f, 6), label_s)
                if self._marker_backlog:
                    if onset_f <= self._marker_old_max and key in self._marker_seen_set:
                        continue  # replayed pre-disconnect marker
                    if onset_f > self._marker_old_max:
                        self._marker_backlog = False  # reached fresh markers
                self._marker_seen.append(key)
                self._marker_seen_set.add(key)
                while len(self._marker_seen) > 4096:
                    self._marker_seen_set.discard(self._marker_seen.popleft())
                self._marker_old_max = max(self._marker_old_max, onset_f)
                self._event_seq += 1
                self._events.append(
                    Event(
                        onset=onset_f,
                        duration=0.0,
                        label=label_s,
                        id=f"{self.marker_name or 'marker'}-{self._event_seq}",
                    )
                )

    def _push_signal(self, read) -> None:
        chunk = read.chunk
        ts = chunk.timestamps
        offset = self._signal.clock_offset
        local_ts = ts + offset if ts is not None else None
        if local_ts is not None and local_ts.size:
            tol = max(0.05, 10.0 / (self.sfreq or 200.0))
            below = local_ts < (self._cur_ts_high - tol)
            if np.isfinite(self._cur_ts_high) and below.any():
                # §F: clock reset — the new epoch re-covers timestamp space
                # the old epoch already used, so retained marker events at
                # or below the old horizon are ambiguous and dropped.
                k = int(np.argmax(below))
                horizon = self._cur_ts_high
                self._epoch_resets += 1
                with self._events_lock:
                    self._events = deque(e for e in self._events if e.onset > horizon)
                self._cur_ts_high = float(local_ts[k:].max())
            elif float(local_ts[-1]) > self._cur_ts_high:
                self._cur_ts_high = float(local_ts[-1])
            self._ts_watermark = max(self._ts_watermark, float(local_ts[-1]))
        # events are attached at read time (read_chunk/consumer), not stored
        # per chunk — the RingBuffer keeps only (data, ts)
        self._buf.append(chunk.data, local_ts)
        self._prune_events()

    def _prune_events(self) -> None:
        """Drop marker events older than the buffer horizon.

        The horizon tracks the *furthest* signal time ever seen, so a clock
        reset cannot stall pruning or resurrect stale events (§F).
        """
        if not np.isfinite(self._ts_watermark):
            return
        cutoff = self._ts_watermark - self.max_buffer_s
        with self._events_lock:
            while self._events and self._events[0].onset < cutoff:
                self._events.popleft()
