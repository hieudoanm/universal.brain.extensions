"""BrainFlow acquisition source.

Streams any BrainFlow-supported board (see ``brainflow.board_shim.BoardIds``)
into an in-memory ring buffer of ``(channels, samples)`` float32 arrays.

    from universal_brain_brainflow import BrainflowSource
    from brainflow.board_shim import BoardIds

    src = BrainflowSource(BoardIds.CYTON_BOARD, serial_port="/dev/ttyUSB0")
    src.start()
    window = src.read(256)   # -> (n_channels, <=256) or None on timeout
    src.stop()
"""

from __future__ import annotations

import threading
import time
from typing import Self

import numpy as np
from brainflow.board_shim import BoardShim, BrainFlowInputParams

DEFAULT_BUFFER_S = 30.0


class BrainflowSource:
    """Poll a BrainFlow board on a background thread into a ring buffer."""

    def __init__(
        self,
        board_id: int,
        *,
        serial_port: str | None = None,
        mac_address: str | None = None,
        ip_protocol: int | None = None,
        ip_address: str | None = None,
        ip_port: str | None = None,
        timeout: float = 10.0,
        preset: int = 0,
        poll_samples: int = 32,
        buffer_s: float = DEFAULT_BUFFER_S,
    ) -> None:
        params = BrainFlowInputParams()
        params.timeout = timeout
        if serial_port is not None:
            params.serial_port = serial_port
        if mac_address is not None:
            params.mac_address = mac_address
        if ip_protocol is not None:
            params.ip_protocol = ip_protocol
        if ip_address is not None:
            params.ip_address = ip_address
        if ip_port is not None:
            params.ip_port = ip_port

        self.board_id = int(board_id)
        self.preset = int(preset)
        self.buffer_s = float(buffer_s)
        self._poll_samples = int(poll_samples)
        self._shim = BoardShim(self.board_id, params)

        self._chunks: list[np.ndarray] = []
        self._size = 0
        self._max_samples: int | None = None
        self._lock = threading.Lock()
        self._running = False
        self._thread: threading.Thread | None = None
        self._sfreq = 0.0
        self._n_channels = 0
        self._dropped = 0

    # -- metadata (valid after start()) -------------------------------------

    @property
    def sfreq(self) -> float:
        return self._sfreq

    @property
    def n_channels(self) -> int:
        return self._n_channels

    @property
    def channel_names(self) -> list[str]:
        return [f"ch{i}" for i in range(self._n_channels)]

    @property
    def channel_units(self) -> list[str | None]:
        # BrainFlow does not expose per-channel physical units.
        return [None] * self._n_channels

    @property
    def dropped_samples(self) -> int:
        """Total samples discarded by ring-buffer overflow since start()."""
        return self._dropped

    # -- lifecycle -----------------------------------------------------------

    def start(self) -> None:
        self._shim.prepare_session()
        try:
            self._sfreq = float(self._shim.get_board_sampling_rate(self.preset))
            self._n_channels = BoardShim.get_num_rows(self.board_id, self.preset)
            self._max_samples = max(1, int(self._sfreq * self.buffer_s))
            self._shim.start_stream()
        except Exception:
            self._shim.release_session()
            raise
        self._running = True
        self._thread = threading.Thread(
            target=self._pump, daemon=True, name="brainflow-source"
        )
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        try:
            self._shim.stop_stream()
        finally:
            self._shim.release_session()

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
        while self._running:
            try:
                data = self._shim.get_board_data(self._poll_samples, self.preset)
            except Exception:  # noqa: BLE001 - device/stream errors end the pump
                break
            if data is not None and getattr(data, "size", 0):
                self._push(np.asarray(data, dtype=np.float32))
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
