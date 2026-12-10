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
        return len(self._events)

    # -- lifecycle ---------------------------------------------------------

    def start(self) -> None:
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

    def _open_markers(self) -> None:
        """Resolve + open the marker inlet; absent markers are not fatal."""
        infos = pylsl.resolve_streams(
            name=self.marker_name,
            type=self.marker_type,
            timeout=self.resolve_timeout,
        )
        if not infos:
            self._marker_inlet = None
            return
        inlet = pylsl.StreamInlet(infos[0], max_buflen=0, max_chunklen=0)
        inlet.open_stream()
        self._marker_inlet = inlet
        try:
            self._marker_offset = float(inlet.time_correction())
        except Exception:  # noqa: BLE001
            self._marker_offset = 0.0

    def stop(self) -> None:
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
            events=self._events_in(ts[0], ts[-1]) if ts is not None else [],
            source_id=self.signal_name or "lsl-coord",
            metadata={
                "coordinator": True,
                "marker_stream": self.marker_name,
                "signal_clock_offset": self._signal.clock_offset,
                "marker_clock_offset": self._marker_offset,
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
            },
        }

    def _events_for_read(self, read) -> list[Event]:
        """Events overlapping a CursorRead's timestamp span."""
        ts = read.timestamps
        if ts is None or ts.size == 0:
            return []
        return self._events_in(float(ts[0]), float(ts[-1]))

    def _events_in(self, t0: float, t1: float) -> list[Event]:
        return [e for e in self._events if t0 <= e.onset <= t1]

    # -- pump ---------------------------------------------------------------

    def _pump(self) -> None:
        consumer = self._signal_consumer
        inlet = self._marker_inlet
        try:
            while self._running:
                self._drain_markers(inlet)
                if consumer is None:
                    break
                read = consumer.read_new(timeout=0.2)
                if read is None:
                    continue
                self._push_signal(read)
        except Exception as exc:  # noqa: BLE001 — surfaced via last_error
            self._error = exc
            self._state = "error"

    def _push_signal(self, read) -> None:
        chunk = read.chunk
        ts = chunk.timestamps
        offset = self._signal.clock_offset
        local_ts = ts + offset if ts is not None else None
        # events are attached at read time (read_chunk/consumer), not stored
        # per chunk — the RingBuffer keeps only (data, ts)
        self._buf.append(chunk.data, local_ts)
        self._prune_events()

    def _drain_markers(self, inlet) -> None:
        if inlet is None:
            return
        try:
            got = inlet.pull_chunk(timeout=0.0, max_samples=1024)
        except Exception as exc:
            raise RuntimeError(f"marker stream pull failed: {exc}") from exc
        if not got or got[0] is None:
            return
        samples, timestamps = got
        if timestamps is None:
            return
        ts_arr = np.asarray(timestamps, dtype=np.float64) + self._marker_offset
        flat_samples = np.asarray(samples, dtype=object).reshape(-1)
        for label, onset in zip(flat_samples, ts_arr, strict=False):
            self._events.append(
                Event(onset=float(onset), duration=0.0, label=_decode_marker(label))
            )

    def _prune_events(self) -> None:
        """Drop marker events older than the buffer horizon."""
        ts = self._buf.last_timestamps()
        if ts is None or ts.size == 0:
            return
        cutoff = float(ts[-1]) - self.max_buffer_s
        while self._events and self._events[0].onset < cutoff:
            self._events.popleft()
