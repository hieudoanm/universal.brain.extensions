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
from typing import Any, ClassVar

import numpy as np
from universal_brain_contract import StreamChunk

from .catalogue import DEVICES, MODALITIES, SIZES

_FILE_ONLY_MODALITIES = {"fmri", "fnirs"}


class StreamWindower:
    """Sliding windows over a stream of StreamChunks.

    ``push(chunk)`` returns the list of *completed* windows (each a
    StreamChunk covering ``window_s`` seconds, ``overlap`` fraction shared
    with the previous window). Two explicit modes (Reliable Streaming M2):

    - ``mode="samples"`` — windows by sample count. For regular,
      validated sampling only.
    - ``mode="timestamps"`` — windows by sample timestamps. For irregular
      or asynchronous streams (e.g. LSL). Chunks without timestamps are
      rejected in this mode.
    - ``mode="auto"`` (default) — timestamps when chunks carry them,
      resolved on the first ``push`` and then fixed.

    Timestamp mode detects timing anomalies per sample interval:

    - ``gap`` — interval longer than ``1.5 / sfreq`` (missing samples);
    - ``duplicate`` — identical consecutive timestamps;
    - ``out_of_order`` / ``clock_reset`` — negative intervals;
    - ``rate_change`` — an emitted window whose implied rate deviates
      >15% from ``sfreq``.

    ``gap_policy`` controls windows containing a discontinuity:

    - ``"reject"`` — discard them (default-safe: no fabricated continuity);
    - ``"split"`` — same, plus drop the incomplete pre-gap segment so the
      next segment starts clean;
    - ``"allow"`` — emit them anyway; the caller explicitly accepts gaps.

    No samples are ever interpolated or fabricated. Incomplete trailing
    windows are held until enough data arrives. Window StreamChunks
    inherit channel names/types/units, source/subject/session IDs and
    metadata from the first chunk seen (M3); events are assigned to every
    window whose time span intersects the event interval — an event
    overlapping N windows appears in all N, with its original
    stream-clock ``onset`` preserved.
    """

    _GAP_POLICIES: ClassVar[set[str]] = {"reject", "split", "allow"}
    _MODES: ClassVar[set[str]] = {"auto", "samples", "timestamps"}

    def __init__(
        self,
        window_s: float,
        sfreq: float,
        overlap: float = 0.0,
        max_buffer_s: float = 60.0,
        mode: str = "auto",
        gap_policy: str = "split",
    ) -> None:
        if window_s <= 0:
            raise ValueError("window_s must be > 0")
        if sfreq <= 0:
            raise ValueError("sfreq must be > 0")
        if not 0.0 <= overlap < 1.0:
            raise ValueError("overlap must be in [0, 1)")
        if mode not in self._MODES:
            raise ValueError(f"mode must be one of {sorted(self._MODES)}")
        if gap_policy not in self._GAP_POLICIES:
            raise ValueError(f"gap_policy must be one of {sorted(self._GAP_POLICIES)}")
        self.window_s = float(window_s)
        self.sfreq = float(sfreq)
        self.overlap = float(overlap)
        self.hop_s = self.window_s * (1.0 - self.overlap)
        self.mode = mode
        self.gap_policy = gap_policy
        self._win_samples = round(self.window_s * self.sfreq)
        self._hop_samples = round(self.hop_s * self.sfreq)
        self._max_samples = int(max_buffer_s * self.sfreq)
        # pending data: (channels, samples) + optional timestamps
        self._data: np.ndarray | None = None
        self._ts: np.ndarray | None = None
        self._bad: np.ndarray | None = None  # per-interval anomaly flags
        self._resolved_mode: str | None = None
        self._template: StreamChunk | None = None
        self._events: list = []  # accumulated across chunks (M3)
        self._abs_start = 0  # absolute sample index of pending[0]
        self._win_start_ts: float | None = None  # timestamp-mode window grid
        self._dropped = 0
        self._emitted = 0
        self._rejected = 0
        self._anomalies = {
            "gap": 0,
            "duplicate": 0,
            "out_of_order": 0,
            "clock_reset": 0,
            "rate_change": 0,
        }

    # -- state ----------------------------------------------------------

    @property
    def dropped_samples(self) -> int:
        """Samples lost to buffer overflow."""
        return self._dropped

    @property
    def rejected_windows(self) -> int:
        """Windows discarded for containing a timing discontinuity."""
        return self._rejected

    @property
    def timing_anomalies(self) -> dict[str, int]:
        """Cumulative count of detected timing anomalies by kind."""
        return dict(self._anomalies)

    @property
    def resolved_mode(self) -> str | None:
        """The mode actually in use (``None`` until the first push)."""
        return self._resolved_mode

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
        if self.mode == "auto":
            if self._resolved_mode is None:
                self._resolved_mode = (
                    "timestamps" if chunk.timestamps is not None else "samples"
                )
            mode = self._resolved_mode
        else:
            mode = self.mode
            self._resolved_mode = mode
        if mode == "timestamps" and chunk.timestamps is None:
            raise ValueError("timestamp mode requires chunks with timestamps")
        self._template = self._template or chunk
        self._events.extend(chunk.events)
        self._append(chunk, mode)
        windows = (
            self._drain_timestamps() if mode == "timestamps" else self._drain_samples()
        )
        self._emitted += len(windows)
        self._prune_events()
        return windows

    def _prune_events(self) -> None:
        """Drop events that can no longer intersect any future window."""
        if not self._events:
            return
        floor = self._win_start_ts
        if floor is None:
            floor = (
                float(self._ts[0])
                if self._ts is not None and self._ts.size
                else self._abs_start / self.sfreq
            )
        self._events = [
            ev for ev in self._events if ev.onset + max(ev.duration, 0.0) >= floor
        ]

    def _append(self, chunk: StreamChunk, mode: str) -> None:
        data = chunk.as_array()
        ts_arr = chunk.timestamps
        if ts_arr is not None:
            ts_arr = np.asarray(ts_arr, dtype=np.float64)
            if ts_arr.size != data.shape[1]:
                ts_arr = None
        timed = mode == "timestamps" and ts_arr is not None
        if self._data is None:
            self._data, self._ts = data, ts_arr
            if timed:
                for d in np.diff(ts_arr):
                    self._count_kind(self._classify_interval(float(d)))
                self._sort_pending()
        else:
            if ts_arr is not None and self._ts is not None:
                if timed:
                    # count arrival-order anomalies: chunk-boundary interval
                    # plus the chunk's own diffs (pre-sort)
                    self._count_kind(
                        self._classify_interval(float(ts_arr[0] - self._ts[-1]))
                    )
                    for d in np.diff(ts_arr):
                        self._count_kind(self._classify_interval(float(d)))
                self._data = np.concatenate([self._data, data], axis=1)
                self._ts = np.concatenate([self._ts, ts_arr])
                if timed:
                    self._sort_pending()
                else:
                    self._bad = None
            else:
                self._data = np.concatenate([self._data, data], axis=1)
                self._ts = None
                self._bad = None
        # bound memory
        if self._data.shape[1] > self._max_samples:
            excess = self._data.shape[1] - self._max_samples
            self._drop_front(excess)
            self._dropped += excess

    # -- timestamp mode --------------------------------------------------

    def _classify_interval(self, d: float) -> str | None:
        """Classify one inter-sample interval; None = clean."""
        dt = 1.0 / self.sfreq
        if d == 0:
            return "duplicate"
        if d < 0:
            return "clock_reset" if d < -10 * dt else "out_of_order"
        if d > 1.5 * dt:
            return "gap"
        return None

    def _count_kind(self, kind: str | None) -> None:
        if kind:
            self._anomalies[kind] += 1

    def _sort_pending(self) -> None:
        """Stable-sort pending samples by timestamp and rebuild bad flags.

        Timestamp mode repairs out-of-order arrivals (counted as anomalies
        at append time) so window boundaries stay meaningful; duplicate
        timestamps and gaps remain flagged and reject their windows.
        """
        order = np.argsort(self._ts, kind="stable")
        if not np.array_equal(order, np.arange(order.size)):
            self._data = self._data[:, order]
            self._ts = self._ts[order]
        d = np.diff(self._ts)
        dt = 1.0 / self.sfreq
        self._bad = (d <= 0.0) | (d > 1.5 * dt)

    def _drop_front(self, n: int) -> None:
        """Discard the first ``n`` pending samples (all structures)."""
        if self._data is None or n <= 0:
            return
        n = min(n, self._data.shape[1])
        self._data = self._data[:, n:]
        self._abs_start += n
        if self._ts is not None:
            self._ts = self._ts[n:]
        if self._bad is not None:
            self._bad = self._bad[n:]
        if self._data.shape[1] == 0:
            self._data = None
            self._ts = None
            self._bad = None
            self._win_start_ts = None

    def _drain_timestamps(self) -> list[StreamChunk]:
        out: list[StreamChunk] = []
        ts = self._ts
        if ts is None or ts.size < 2:
            return out
        n = ts.size
        # data trimmed by overflow may have moved ts[0] past the grid —
        # realign rather than emit windows missing their leading samples
        if self._win_start_ts is None or self._win_start_ts < float(ts[0]):
            self._win_start_ts = float(ts[0])
        while True:
            start = self._win_start_ts
            end = start + self.window_s
            i1 = int(np.searchsorted(ts, end, "left"))
            i0 = int(np.searchsorted(ts, start, "left"))
            # complete once a sample at/after `end` exists, or the buffer
            # tail's coverage (last ts + one nominal period) reaches `end`
            dt = 1.0 / self.sfreq
            complete = i1 < n or (i1 == n and i1 > i0 and float(ts[i1 - 1]) + dt >= end)
            if not complete:
                break
            has_bad = bool(
                i1 - i0 > 1 and self._bad is not None and self._bad[i0 : i1 - 1].any()
            )
            if i1 > i0:
                # implied-rate check runs on every complete candidate,
                # emitted or not — drift is detected even inside gaps
                wts = self._ts[i0:i1]
                if wts.size > 1:
                    span = float(wts[-1] - wts[0])
                    if span > 0:
                        implied = (wts.size - 1) / span
                        if abs(implied - self.sfreq) / self.sfreq > 0.15:
                            self._anomalies["rate_change"] += 1
            emit = i1 > i0
            if emit and has_bad and self.gap_policy != "allow":
                self._rejected += 1
                emit = False
            if emit:
                out.append(self._make_window(i0, i1))
            self._win_start_ts = start + self.hop_s
        if self.gap_policy == "split" and self._bad is not None and self._bad.any():
            # terminate the segment: drop everything before the first bad
            # interval's right-hand sample and realign the window grid
            b = int(np.argmax(self._bad)) + 1
            self._drop_front(b)
            if self._ts is not None and self._ts.size:
                self._win_start_ts = float(self._ts[0])
        return out

    def _drain_samples(self) -> list[StreamChunk]:
        out: list[StreamChunk] = []
        while self._data is not None and self._data.shape[1] >= self._win_samples:
            out.append(self._make_window(0, self._win_samples))
            self._drop_front(self._hop_samples)
        return out

    # -- window construction --------------------------------------------

    def _window_bounds(self, i0: int, i1: int) -> tuple[float, float]:
        """(start_s, end_s) covered by window samples ``i0:i1``."""
        if self._ts is not None and i1 > i0:
            dt = 1.0 / self.sfreq
            return float(self._ts[i0]), float(self._ts[i1 - 1]) + dt
        start = self._abs_start / self.sfreq
        return start, start + self.window_s

    @staticmethod
    def _event_in_window(ev, w_start: float, w_end: float) -> bool:
        """Half-open intersection: [onset, onset+duration) vs [w_start, w_end).

        Point events (duration 0) match ``w_start <= onset < w_end`` so an
        event exactly on the left boundary is included and one exactly on
        the right boundary is not. ``ev.onset`` keeps its original
        stream-clock value in the emitted window.
        """
        end = ev.onset + max(ev.duration, 0.0)
        if ev.duration <= 0:
            return w_start <= ev.onset < w_end
        return ev.onset < w_end and end > w_start

    def _make_window(self, i0: int, i1: int) -> StreamChunk:
        t = self._template
        w_start, w_end = self._window_bounds(i0, i1)
        events = [
            ev for ev in self._events if self._event_in_window(ev, w_start, w_end)
        ]
        return StreamChunk(
            data=self._data[:, i0:i1],
            timestamps=self._ts[i0:i1] if self._ts is not None else None,
            sampling_rate=self.sfreq,
            channel_names=list(t.channel_names) if t else [],
            channel_types=list(t.channel_types) if t else [],
            units=list(t.units) if t else [],
            events=events,
            source_id=t.source_id if t else "windower",
            subject_id=t.subject_id if t else None,
            session_id=t.session_id if t else None,
            metadata=dict(t.metadata) if t else {},
        )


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
