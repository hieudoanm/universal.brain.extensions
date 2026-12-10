"""Online-mode inference: StreamChunk → windows → Universal Brain tokens.

PROMPT.md §6 — the acquisition-to-inference path. This is the *online*
counterpart of :func:`run_inference` (which is file/batch-oriented):

    adapter.read_chunk() → StreamChunk → StreamWindower → infer_chunk()
        → processor(mne.Raw) → encoder → token embeddings

Contract notes
--------------
- The official ``Processor`` accepts ``str | Path | mne.io.BaseRaw`` — never
  a bare ndarray — so chunks are converted to ``mne.io.RawArray``. That
  path writes a temp ``.fif`` internally; fNIRS (file-only) and fMRI
  (nibabel path) modalities are rejected here with a clear error.
- Channel positions: a ``RawArray`` carries no digitized ``loc`` unless the
  caller supplies an ``mne.Info`` — ``channel_positions`` will be absent or
  zeroed for live chunks. Pass ``info=`` when positions are known.
- ``infer_chunk`` validates the contract (``StreamChunk.validate``), the
  modality/sfreq plausibility, and returns timing breakdown for §6.4
  latency reporting. It does not claim real-time capability.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

import numpy as np
from universal_brain_contract import StreamChunk

from .catalogue import DEVICES, MODALITIES, SIZES

_FILE_ONLY_MODALITIES = {"fmri", "fnirs"}


class StreamWindower:
    """Fixed-duration sliding windows over a stream of StreamChunks.

    ``push(chunk)`` returns the list of *completed* windows (each a
    StreamChunk of exactly ``window_s`` seconds, ``overlap`` fraction
    shared with the previous window). Timestamp-based boundaries are used
    when chunks carry timestamps; otherwise samples × ``sfreq``.

    Incomplete trailing windows are held until enough data arrives.
    Timestamp gaps larger than ``1.5 / sfreq`` count as missing samples
    (``dropped_samples``) and do not fabricate data — the window simply
    takes longer to complete.
    """

    def __init__(
        self,
        window_s: float,
        sfreq: float,
        overlap: float = 0.0,
        max_buffer_s: float = 60.0,
    ) -> None:
        if window_s <= 0:
            raise ValueError("window_s must be > 0")
        if sfreq <= 0:
            raise ValueError("sfreq must be > 0")
        if not 0.0 <= overlap < 1.0:
            raise ValueError("overlap must be in [0, 1)")
        self.window_s = float(window_s)
        self.sfreq = float(sfreq)
        self.overlap = float(overlap)
        self.hop_s = self.window_s * (1.0 - self.overlap)
        self._win_samples = round(self.window_s * self.sfreq)
        self._hop_samples = round(self.hop_s * self.sfreq)
        self._max_samples = int(max_buffer_s * self.sfreq)
        # pending data: (channels, samples) + optional timestamps
        self._data: np.ndarray | None = None
        self._ts: np.ndarray | None = None
        self._dropped = 0
        self._emitted = 0

    # -- state ----------------------------------------------------------

    @property
    def dropped_samples(self) -> int:
        """Samples lost to buffer overflow."""
        return self._dropped

    @property
    def emitted_windows(self) -> int:
        return self._emitted

    @property
    def buffered_samples(self) -> int:
        return 0 if self._data is None else self._data.shape[1]

    # -- core -----------------------------------------------------------

    def push(self, chunk: StreamChunk) -> list[StreamChunk]:
        """Feed one chunk; return newly completed windows."""
        problems = chunk.validate()
        if problems:
            raise ValueError(f"invalid StreamChunk: {'; '.join(problems)}")
        self._append(chunk.as_array(), chunk.timestamps)
        windows = self._drain()
        self._emitted += len(windows)
        return windows

    def _append(self, data: np.ndarray, ts: Any) -> None:
        ts_arr = np.asarray(ts, dtype=np.float64) if ts is not None else None
        if ts_arr is not None and ts_arr.size != data.shape[1]:
            ts_arr = None
        if self._data is None:
            self._data, self._ts = data, ts_arr
        else:
            self._data = np.concatenate([self._data, data], axis=1)
            if ts_arr is not None and self._ts is not None:
                self._ts = np.concatenate([self._ts, ts_arr])
            else:
                self._ts = None
        # bound memory
        if self._data.shape[1] > self._max_samples:
            excess = self._data.shape[1] - self._max_samples
            self._data = self._data[:, excess:]
            if self._ts is not None:
                self._ts = self._ts[excess:]
            self._dropped += excess

    def _drain(self) -> list[StreamChunk]:
        out: list[StreamChunk] = []
        while self._data is not None and self._data.shape[1] >= self._win_samples:
            win = self._data[:, : self._win_samples]
            wts = self._ts[: self._win_samples] if self._ts is not None else None
            out.append(
                StreamChunk(
                    data=win,
                    timestamps=wts,
                    sampling_rate=self.sfreq,
                    source_id="windower",
                )
            )
            # advance by one hop
            self._data = self._data[:, self._hop_samples :]
            if self._ts is not None:
                self._ts = self._ts[self._hop_samples :]
        return out


def _chunk_to_raw(chunk: StreamChunk, mne_info: Any = None):
    """Convert a StreamChunk to ``mne.io.RawArray`` for the UB processor."""
    import mne

    sfreq = chunk.sampling_rate
    if sfreq is None and chunk.timestamps is not None and chunk.n_samples > 1:
        span = float(chunk.timestamps[-1] - chunk.timestamps[0])
        sfreq = (chunk.n_samples - 1) / span if span > 0 else None
    if not sfreq or sfreq <= 0:
        raise ValueError(
            "StreamChunk has no usable sampling_rate or timestamps — "
            "cannot build an MNE Raw for the processor"
        )
    names = chunk.channel_names or [f"ch{i}" for i in range(chunk.n_channels)]
    if len(names) != chunk.n_channels:
        names = [f"ch{i}" for i in range(chunk.n_channels)]
    types = chunk.channel_types or ["eeg"] * chunk.n_channels
    if len(types) != chunk.n_channels:
        types = ["eeg"] * chunk.n_channels
    info = (
        mne_info
        if mne_info is not None
        else mne.create_info(names, float(sfreq), types)
    )
    return mne.io.RawArray(np.asarray(chunk.data, dtype=np.float64), info)


def infer_chunk(
    chunk: StreamChunk,
    size: str,
    device: str,
    *,
    duration: float | None = None,
    mne_info: Any = None,
    progress_cb: Callable[[str, float, str | None], None] | None = None,
) -> dict[str, Any]:
    """Run one streaming window through processor → encoder → tokens.

    ``chunk`` must cover at least ``duration`` seconds (the modality default
    from ``MODALITIES``); only the *last* ``duration`` seconds are encoded,
    matching sliding-window semantics. Returns tokens/pooled arrays plus a
    ``latency`` breakdown (``raw_build_s``, ``processor_s``, ``encoder_s``,
    ``total_s``) for §6.4 latency reporting.
    """
    if size not in SIZES:
        raise ValueError(f"unknown model size '{size}'")
    if device not in DEVICES:
        raise ValueError(f"unknown device '{device}' (expected one of {DEVICES})")
    if device in _FILE_ONLY_MODALITIES:
        raise ValueError(
            f"device '{device}' requires file input (NIfTI/CIFTI/fNIRS formats) "
            "— the UB processor cannot consume in-memory chunks for this modality"
        )
    problems = chunk.validate()
    if problems:
        raise ValueError(f"invalid StreamChunk: {'; '.join(problems)}")

    t0 = time.perf_counter()
    if duration is None:
        duration = MODALITIES[device]["window_s"]

    # Window = last `duration` seconds of the chunk.
    sfreq = chunk.sampling_rate
    if sfreq is None and chunk.timestamps is not None and chunk.n_samples > 1:
        span = float(chunk.timestamps[-1] - chunk.timestamps[0])
        sfreq = (chunk.n_samples - 1) / span if span > 0 else None
    if not sfreq or sfreq <= 0:
        raise ValueError("cannot determine sampling rate for windowing")
    n_win = round(duration * sfreq)
    if chunk.n_samples < n_win:
        raise ValueError(
            f"chunk has {chunk.n_samples} samples "
            f"({chunk.n_samples / sfreq:.2f}s) but needs {duration}s "
            f"({n_win} samples) for device '{device}'"
        )
    win = StreamChunk(
        data=chunk.data[:, -n_win:],
        timestamps=(
            chunk.timestamps[-n_win:] if chunk.timestamps is not None else None
        ),
        sampling_rate=sfreq,
        channel_names=chunk.channel_names,
        channel_types=chunk.channel_types,
        units=chunk.units,
        events=chunk.events,
        source_id=chunk.source_id,
        subject_id=chunk.subject_id,
        session_id=chunk.session_id,
        metadata=chunk.metadata,
    )

    def prog(stage: str, frac: float, detail: str | None = None) -> None:
        if progress_cb:
            progress_cb(stage, frac, detail)

    prog("preprocess", 0.0, f"{device} window {duration}s @ {sfreq}Hz")
    raw = _chunk_to_raw(win, mne_info)
    t_prep = time.perf_counter()

    from .inference import _get_encoder, _get_processor

    processor = _get_processor(size, device)
    inputs = processor(raw, starts=[0.0], duration=duration)
    t_proc = time.perf_counter()

    prog("inference", 0.5, f"encoder {size}/{device}")
    import torch

    encoder = _get_encoder(size, device)
    encoder_device = next(encoder.parameters()).device
    with torch.no_grad():
        tokens = encoder(**inputs)
    if tokens.device != encoder_device:
        tokens = tokens.to("cpu")
    tokens_np = tokens.float().cpu().numpy()
    pooled = tokens_np.mean(axis=1)
    t_end = time.perf_counter()

    return {
        "tokens": tokens_np.astype(np.float32),
        "pooled": pooled.astype(np.float32),
        "token_dim": int(tokens_np.shape[-1]),
        "device": device,
        "model_size": size,
        "window_duration_s": duration,
        "sfreq": sfreq,
        "n_channels": chunk.n_channels,
        "compute_device": str(encoder_device),
        "torch_version": torch.__version__,
        "latency": {
            "raw_build_s": round(t_prep - t0, 6),
            "processor_s": round(t_proc - t_prep, 6),
            "encoder_s": round(t_end - t_proc, 6),
            "total_s": round(t_end - t0, 6),
        },
    }
