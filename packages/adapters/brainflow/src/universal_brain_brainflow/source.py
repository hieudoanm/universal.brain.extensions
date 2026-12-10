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
from universal_brain_contract import RingBuffer, StreamChunk
from universal_brain_contract.consumer import StreamConsumer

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

        self._buf: RingBuffer | None = None
        self._running = False
        self._state = "idle"  # idle | running | stopped | error
        self._error: Exception | None = None
        self._thread: threading.Thread | None = None
        self._sfreq = 0.0
        self._n_channels = 0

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
    def channel_types(self) -> list[str]:
        # BrainFlow does not identify channel types — unknown, not "eeg".
        return [""] * self._n_channels

    @property
    def dropped_samples(self) -> int:
        """Total samples discarded by ring-buffer overflow since start()."""
        return self._buf.dropped if self._buf else 0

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
        self._shim.prepare_session()
        try:
            self._sfreq = float(self._shim.get_board_sampling_rate(self.preset))
            self._n_channels = BoardShim.get_num_rows(self.board_id, self.preset)
            self._buf = RingBuffer(max_samples=max(1, int(self._sfreq * self.buffer_s)))
            self._shim.start_stream()
        except Exception:
            self._shim.release_session()
            raise
        self._running = True
        self._state = "running"
        self._thread = threading.Thread(
            target=self._pump, daemon=True, name="brainflow-source"
        )
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        if self._state == "running":
            self._state = "stopped"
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
        return self._window(n_samples, timeout)

    def read_chunk(
        self, n_samples: int | None = None, timeout: float = 1.0
    ) -> StreamChunk | None:
        """Return the newest window as a StreamChunk, or None on timeout.

        BrainFlow provides no per-sample timestamps — ``timestamps`` is
        None and ``sampling_rate`` carries the board rate. Channel names
        are positional (``ch0..N``) and types/units unknown; the board id,
        preset and connection kwargs are preserved in ``metadata``.
        """
        data = self._window(n_samples, timeout)
        if data is None:
            return None
        return StreamChunk(data=data, timestamps=None, **self._meta())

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
            "source_id": f"brainflow:{self.board_id}",
            "metadata": {
                "board_id": self.board_id,
                "preset": self.preset,
                "board_name": getattr(self, "board_name", None),
            },
        }

    def _window(self, n_samples: int | None, timeout: float) -> np.ndarray | None:
        buf = self._buf
        if buf is None:
            return None
        need = int(n_samples) if n_samples else 1
        deadline = time.monotonic() + timeout
        while buf.size < need and time.monotonic() < deadline and self._running:
            time.sleep(0.005)
        data, _ts = buf.newest(n_samples)
        return data

    def _pump(self) -> None:
        while self._running:
            try:
                data = self._shim.get_board_data(self._poll_samples, self.preset)
            except Exception as exc:  # noqa: BLE001 - surfaced via last_error
                self._error = exc
                self._state = "error"
                break
            if data is not None and getattr(data, "size", 0):
                self._push(np.asarray(data, dtype=np.float32))
            else:
                time.sleep(0.005)

    def _push(self, arr: np.ndarray) -> None:
        if self._buf is None:
            # Tests may push before start(); bound by buffer_s once sfreq
            # is known, else fall back to the chunk-count cap.
            cap = max(1, int(self._sfreq * self.buffer_s)) if self._sfreq > 0 else None
            self._buf = RingBuffer(max_samples=cap)
        self._buf.append(arr)
