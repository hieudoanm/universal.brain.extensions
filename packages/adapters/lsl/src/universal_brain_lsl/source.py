"""LSL acquisition source.

Resolves a Lab Streaming Layer stream (EEG, here optimized for brain
signals but works for any numeric stream) and buffers incoming chunks on a
background thread. ``read(n)`` returns the newest ``(channels, n)`` window;
``read_chunk(n)`` returns the same window as a
:class:`universal_brain_contract.StreamChunk` with timestamps and channel
metadata preserved. ``consumer()`` returns a per-consumer incremental
reader (``read_new``) that delivers each sample exactly once — use it for
inference pipelines instead of repeated ``read_chunk`` snapshots.

    from universal_brain_lsl import LslSource

    src = LslSource(stream_name="OpenBCI_GUI", stream_type="EEG")
    src.start()
    window = src.read(256)
    chunk = src.read_chunk(256)   # StreamChunk with timestamps + metadata
    src.stop()
"""

from __future__ import annotations

import threading
import time
from typing import Self

import numpy as np
import pylsl
from universal_brain_contract import RingBuffer, StreamChunk
from universal_brain_contract.consumer import StreamConsumer

DEFAULT_BUFFER_S = 30.0


class LslSource:
    """Pull chunks from an LSL inlet into a ring buffer."""

    def __init__(
        self,
        stream_name: str | None = None,
        stream_type: str = "EEG",
        *,
        max_buffer_s: float = DEFAULT_BUFFER_S,
        max_chunk: int = 1024,
        resolve_timeout: float = 5.0,
    ) -> None:
        self.stream_name = stream_name
        self.stream_type = stream_type
        self.max_buffer_s = float(max_buffer_s)
        self.max_chunk = int(max_chunk)
        self.resolve_timeout = float(resolve_timeout)

        self._inlet: pylsl.StreamInlet | None = None
        self._buf: RingBuffer | None = None
        self._max_samples: int | None = None
        self._running = False
        self._state = "idle"  # idle | running | stopped | error
        self._error: Exception | None = None
        self._thread: threading.Thread | None = None
        self._info: pylsl.StreamInfo | None = None

    # -- metadata (valid after start()) -------------------------------------

    @property
    def sfreq(self) -> float:
        """Nominal rate, or one estimated from chunk timestamps.

        LSL streams may report ``nominal_srate=0`` (irregular rate) — in
        that case the rate is estimated from the most recent chunk's
        timestamps. Returns 0.0 only when no timing information exists.
        """
        nominal = float(self._info.nominal_srate) if self._info else 0.0
        if nominal > 0:
            return nominal
        return self._estimate_sfreq()

    @property
    def n_channels(self) -> int:
        return len(self._info.channels) if self._info else 0

    @property
    def channel_names(self) -> list[str]:
        if not self._info:
            return []
        return [ch.label or f"ch{i}" for i, ch in enumerate(self._info.channels)]

    @property
    def channel_types(self) -> list[str]:
        if not self._info:
            return []
        return [(ch.type or "").lower() for ch in self._info.channels]

    @property
    def channel_units(self) -> list[str | None]:
        if not self._info:
            return []
        return [ch.unit or None for ch in self._info.channels]

    @property
    def dropped_samples(self) -> int:
        """Total samples discarded by buffer eviction since start()."""
        return self._buf.dropped if self._buf else 0

    @property
    def clock_offset(self) -> float:
        """Stream-clock → local-clock correction from the inlet (0.0 before
        ``start()`` or when unavailable). Add to chunk timestamps to compare
        with other LSL streams on the same machine."""
        inlet = self._inlet
        if inlet is None:
            return 0.0
        try:
            return float(inlet.time_correction())
        except Exception:  # noqa: BLE001 — offset is best-effort metadata
            return 0.0

    @property
    def buffer(self) -> RingBuffer | None:
        """The underlying ring buffer (``None`` before ``start()``)."""
        return self._buf

    @property
    def state(self) -> str:
        """Lifecycle state: ``idle`` → ``running`` → ``stopped``/``error``."""
        return self._state

    @property
    def last_error(self) -> Exception | None:
        """Exception that ended the pump thread, if any."""
        return self._error

    # -- lifecycle -----------------------------------------------------------

    def start(self) -> None:
        infos = pylsl.resolve_streams(
            name=self.stream_name, type=self.stream_type, timeout=self.resolve_timeout
        )
        if not infos:
            raise RuntimeError(
                f"no LSL stream matching name={self.stream_name!r} "
                f"type={self.stream_type!r}"
            )
        self._info = infos[0]
        self._inlet = pylsl.StreamInlet(
            self._info,
            max_buflen=int(self.max_buffer_s),
            max_chunklen=0,
            as_numpy=True,
        )
        self._inlet.open_stream()
        nominal = float(self._info.nominal_srate)
        self._max_samples = (
            max(1, int(nominal * self.max_buffer_s)) if nominal > 0 else None
        )
        self._buf = RingBuffer(
            max_samples=self._max_samples, max_seconds=self.max_buffer_s
        )
        self._running = True
        self._state = "running"
        self._thread = threading.Thread(
            target=self._pump, daemon=True, name="lsl-source"
        )
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        if self._state == "running":
            self._state = "stopped"
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        if self._inlet is not None:
            self._inlet.close_stream()
            self._inlet = None

    def __enter__(self) -> Self:
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.stop()

    # -- streaming -----------------------------------------------------------

    def read(
        self, n_samples: int | None = None, timeout: float = 1.0
    ) -> np.ndarray | None:
        """Return the newest ``(channels, n_samples)`` window, or None.

        Non-consuming: the window stays in the buffer for subsequent reads.
        """
        buf = self._buf
        if buf is None:
            return None
        need = int(n_samples) if n_samples else 1
        deadline = time.monotonic() + timeout
        while buf.size < need and time.monotonic() < deadline and self._running:
            time.sleep(0.005)
        data, _ts = buf.newest(n_samples)
        return data

    def read_chunk(
        self, n_samples: int | None = None, timeout: float = 1.0
    ) -> StreamChunk | None:
        """Return the newest window as a StreamChunk, or None on timeout.

        Preserves per-sample timestamps, channel names/types/units and the
        stream identity. Events are empty — LSL markers arrive on separate
        streams (resolve a second ``LslSource(stream_type="Markers")``).
        """
        buf = self._buf
        if buf is None:
            return None
        data, ts = self._window(n_samples, timeout, with_ts=True)
        if data is None:
            return None
        return StreamChunk(data=data, timestamps=ts, **self._meta())

    def consumer(self) -> StreamConsumer:
        """Per-consumer incremental reader — ``read_new`` never redelivers.

        Independent of ``read_chunk`` snapshots: each consumer tracks its
        own position, so the inference windower consumes each sample
        exactly once. Raises ``StreamResetError`` after a source restart —
        create a new consumer.
        """
        return StreamConsumer(buffer_fn=lambda: self._buf, meta_fn=self._meta)

    def _meta(self) -> dict:
        """StreamChunk metadata fields shared by read_chunk and consumers."""
        return {
            "sampling_rate": self.sfreq or None,
            "channel_names": self.channel_names,
            "channel_types": self.channel_types,
            "units": self.channel_units,
            "events": [],
            "source_id": self.stream_name or "",
            "metadata": {
                "stream_type": self.stream_type,
                "nominal_srate": float(self._info.nominal_srate)
                if self._info
                else None,
            },
        }

    def _window(
        self, n_samples: int | None, timeout: float, with_ts: bool = False
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        buf = self._buf
        if buf is None:
            return None, None
        need = int(n_samples) if n_samples else 1
        deadline = time.monotonic() + timeout
        while buf.size < need and time.monotonic() < deadline and self._running:
            time.sleep(0.005)
        data, ts = buf.newest(n_samples)
        if data is None:
            return None, None
        if not with_ts:
            ts = None
        return data, ts

    def _pump(self) -> None:
        inlet = self._inlet
        if inlet is None:
            return
        while self._running:
            try:
                chunk, timestamps = inlet.pull_chunk(
                    timeout=0.2, max_samples=self.max_chunk
                )
            except Exception as exc:  # noqa: BLE001 - surfaced via last_error
                self._error = exc
                self._state = "error"
                break
            if chunk is not None and getattr(chunk, "size", 0):
                # pull_chunk returns (samples, channels) — store (channels, samples)
                arr = np.asarray(chunk.T, dtype=np.float32)
                ts = (
                    np.asarray(timestamps, dtype=np.float64)
                    if timestamps is not None
                    else None
                )
                if ts is not None and ts.size != arr.shape[1]:
                    ts = None  # defensive: mismatched timing is worse than none
                self._push(arr, ts)
            else:
                time.sleep(0.005)

    def _estimate_sfreq(self) -> float:
        """Rate from the newest chunk's timestamps (samples/second)."""
        if self._buf is None:
            return 0.0
        ts = self._buf.last_timestamps()
        if ts is None or ts.size < 2:
            return 0.0
        span = float(ts[-1] - ts[0])
        if span <= 0:
            return 0.0
        return (ts.size - 1) / span

    def _push(self, arr: np.ndarray, ts: np.ndarray | None) -> None:
        if self._buf is None:
            # Tests may push before start(); eviction uses timestamps when
            # present, else the nominal-rate sample cap / chunk-count cap.
            self._buf = RingBuffer(
                max_samples=self._max_samples,
                max_seconds=self.max_buffer_s,
            )
        self._buf.append(arr, ts)
