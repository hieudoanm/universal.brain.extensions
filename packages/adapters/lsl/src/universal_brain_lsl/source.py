"""LSL acquisition source.

Resolves a Lab Streaming Layer stream (EEG, here optimized for brain
signals but works for any numeric stream) and buffers incoming chunks on a
background thread. ``read(n)`` returns the newest ``(channels, n)`` window.

    from universal_brain_lsl import LslSource

    src = LslSource(stream_name="OpenBCI_GUI", stream_type="EEG")
    src.start()
    window = src.read(256)
    src.stop()
"""

from __future__ import annotations

import threading
import time
from typing import Self

import numpy as np
import pylsl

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
        self._chunks: list[np.ndarray] = []
        self._size = 0
        self._max_samples: int | None = None
        self._lock = threading.Lock()
        self._running = False
        self._thread: threading.Thread | None = None
        self._info: pylsl.StreamInfo | None = None
        self._dropped = 0

    # -- metadata (valid after start()) -------------------------------------

    @property
    def sfreq(self) -> float:
        return float(self._info.nominal_srate) if self._info else 0.0

    @property
    def n_channels(self) -> int:
        return len(self._info.channels) if self._info else 0

    @property
    def channel_names(self) -> list[str]:
        if not self._info:
            return []
        return [ch.label or f"ch{i}" for i, ch in enumerate(self._info.channels)]

    @property
    def channel_units(self) -> list[str | None]:
        if not self._info:
            return []
        return [ch.unit or None for ch in self._info.channels]

    @property
    def dropped_samples(self) -> int:
        """Total samples discarded by ring-buffer overflow since start()."""
        return self._dropped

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
        self._max_samples = max(1, int(self.sfreq * self.max_buffer_s))
        self._running = True
        self._thread = threading.Thread(
            target=self._pump, daemon=True, name="lsl-source"
        )
        self._thread.start()

    def stop(self) -> None:
        self._running = False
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
        """Return the newest ``(channels, n_samples)`` window, or None."""
        need = int(n_samples) if n_samples else 1
        deadline = time.monotonic() + timeout
        while self._size < need and time.monotonic() < deadline and self._running:
            time.sleep(0.005)
        with self._lock:
            if not self._chunks:
                return None
            data = (
                self._chunks[0]
                if len(self._chunks) == 1
                else np.concatenate(self._chunks, axis=1)
            )
        return data[:, -need:] if n_samples else data

    def _pump(self) -> None:
        inlet = self._inlet
        if inlet is None:
            return
        while self._running:
            try:
                chunk, _offsets = inlet.pull_chunk(
                    timeout=0.2, max_samples=self.max_chunk
                )
            except Exception:  # noqa: BLE001 - device/stream errors end the pump
                break
            if chunk is not None and getattr(chunk, "size", 0):
                # pull_chunk returns (samples, channels) — store (channels, samples)
                self._push(np.asarray(chunk.T, dtype=np.float32))
            else:
                time.sleep(0.005)

    def _push(self, arr: np.ndarray) -> None:
        if arr.ndim == 1:
            arr = arr[None, :]
        with self._lock:
            self._chunks.append(arr)
            self._size += arr.shape[1]
            while self._size > (self._max_samples or 0) and self._chunks:
                excess = self._size - (self._max_samples or 0)
                self._dropped += excess
                first = self._chunks[0]
                if first.shape[1] <= excess:
                    self._size -= first.shape[1]
                    self._chunks.pop(0)
                else:
                    self._chunks[0] = first[:, excess:]
                    self._size -= excess
