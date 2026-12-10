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
        reorder_tolerance_s: float = 0.25,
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
        if reorder_tolerance_s < 0:
            raise ValueError("reorder_tolerance_s must be >= 0")
        self.window_s = float(window_s)
        self.sfreq = float(sfreq)
        self.overlap = float(overlap)
        self.hop_s = self.window_s * (1.0 - self.overlap)
        self.mode = mode
        self.gap_policy = gap_policy
        self.reorder_tolerance_s = float(reorder_tolerance_s)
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
        # §2/§3/§6 reliability state
        self._segment = 0  # incremented on every pending reset / epoch change
        self._pending_discards = 0  # samples dropped by reset_pending()
        self._metadata_changes = 0  # incompatible-metadata segment breaks
        self._seqs: np.ndarray | None = None  # per-pending-sample seq numbers
        self._last_arrival_ts: float | None = None  # arrival-order clock
        self._anomalies = {
            "gap": 0,
            "duplicate": 0,
            "out_of_order": 0,
            "clock_reset": 0,
            "rate_change": 0,
            "sequence_gap": 0,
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
        """Cumulative count of detected stream anomalies by kind."""
        return dict(self._anomalies)

    @property
    def resolved_mode(self) -> str | None:
        """The mode actually in use (``None`` until the first push)."""
        return self._resolved_mode

    @property
    def emitted_windows(self) -> int:
        return self._emitted

    @property
    def segment(self) -> int:
        """Current stream segment — bumped on every pending reset."""
        return self._segment

    @property
    def discarded_pending_samples(self) -> int:
        """Samples dropped from incomplete windows by ``reset_pending``."""
        return self._pending_discards

    @property
    def metadata_changes(self) -> int:
        """Times channel/metadata changed incompatibly mid-stream (§6)."""
        return self._metadata_changes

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

        windows: list[StreamChunk] = []
        if self._metadata_changed(chunk):
            # §6: incompatible channel metadata → emit what is complete,
            # then start a new segment rather than mislabel the samples.
            self._metadata_changes += 1
            windows.extend(self._drain_current(mode))
            self.reset_pending(bump_segment=True)
            self._template = chunk
        else:
            self._template = self._template or chunk
        self._events.extend(chunk.events)

        if mode == "timestamps":
            boundary_reset, parts = self._split_epochs(chunk)
        else:
            boundary_reset, parts = False, [(0, chunk.n_samples)]
        if boundary_reset:
            # the whole chunk is a new epoch — flush old-epoch pending first
            windows.extend(self._drain_current(mode))
            self.reset_pending(bump_segment=True)
        for k, (i0, i1) in enumerate(parts):
            if i1 <= i0:
                continue
            if k > 0:
                # §3 clock-epoch boundary: complete old-epoch windows were
                # drained above; the incomplete tail can never complete —
                # discard it and start the new epoch cleanly.
                windows.extend(self._drain_current(mode))
                self.reset_pending(bump_segment=True)
            part = self._slice_chunk(chunk, i0, i1)
            # seq check only outside timestamp mode: there pending is sorted
            # by timestamp so the tail seq isn't the arrival max, and timed
            # gaps are already rejected via the bad-interval flags.
            if mode != "timestamps" and self._seq_gap(part):
                # §2: pending samples can never form a valid window across
                # a reported sequence gap — preserve completed windows,
                # discard only the incomplete tail, resume on the new side.
                windows.extend(self._drain_current(mode))
                self.reset_pending(bump_segment=True)
                self._anomalies["sequence_gap"] += 1
            self._append(part, mode)
            windows.extend(self._drain_current(mode))
        if mode == "timestamps" and chunk.timestamps is not None and chunk.n_samples:
            self._last_arrival_ts = float(chunk.timestamps[-1])
        self._prune_events()
        self._emitted += len(windows)
        return windows

    # -- segment / epoch handling ----------------------------------------

    def _drain_current(self, mode: str) -> list[StreamChunk]:
        return (
            self._drain_timestamps() if mode == "timestamps" else self._drain_samples()
        )

    def reset_pending(self, *, bump_segment: bool = False) -> int:
        """Discard all buffered samples that belong to incomplete windows.

        Completed windows already emitted are untouched. Returns the number
        of pending samples discarded. ``bump_segment=True`` starts a new
        provenance segment (used for clock epochs and caller-requested
        discontinuity policies); ``False`` resumes in the same segment —
        the gap remains visible via ``dropped_samples``/diagnostics.
        """
        n = 0 if self._data is None else self._data.shape[1]
        self._pending_discards += n
        self._data = None
        self._ts = None
        self._bad = None
        self._seqs = None
        self._abs_start = 0
        self._win_start_ts = None
        if bump_segment:
            self._segment += 1
        return n

    _META_FIELDS: ClassVar[tuple[str, ...]] = (
        "channel_names",
        "channel_types",
        "units",
    )

    def _metadata_changed(self, chunk: StreamChunk) -> bool:
        """§6 — True when channel identity or rate is incompatible.

        Matching array shapes do not imply matching semantics: a renamed
        channel or changed unit means the pending samples can no longer be
        windowed under the old template's labels.
        """
        t = self._template
        if t is None:
            return False
        for f in self._META_FIELDS:
            old = getattr(t, f)
            new = getattr(chunk, f)
            # unknown → known is enrichment, not a break; known → different is
            if old and new and list(old) != list(new):
                return True
        return bool(
            t.sampling_rate is not None
            and chunk.sampling_rate is not None
            and abs(chunk.sampling_rate - t.sampling_rate)
            > 0.01 * max(t.sampling_rate, chunk.sampling_rate)
        )

    def _split_epochs(self, chunk: StreamChunk) -> tuple[bool, list[tuple[int, int]]]:
        """Split a timed chunk at clock-reset boundaries (§3).

        Returns ``(boundary_reset, parts)`` where ``parts`` are ``(i0, i1)``
        column ranges each within one epoch, and ``boundary_reset`` means
        the chunk's first sample already belongs to a new epoch.

        Arrival-order diffs classify anomalies: ``d < -reorder_tolerance_s``
        is a genuine clock reset (new epoch — never sorted across), smaller
        negative diffs are recoverable reordering (sorted within the
        epoch), ``d == 0`` duplicates, ``d > 1.5*dt`` gaps.
        """
        ts = np.asarray(chunk.timestamps, dtype=np.float64)
        n = int(ts.size)
        if n == 0:
            return False, []
        diffs = [float(d) for d in np.diff(ts)]
        # diff i sits between samples i and i+1 → reset starts at i+1;
        # a prepended boundary diff precedes sample 0 → offset 0
        offset = 1
        if self._last_arrival_ts is not None:
            diffs.insert(0, float(ts[0]) - self._last_arrival_ts)
            offset = 0
        d = np.asarray(diffs, dtype=np.float64)
        dt = 1.0 / self.sfreq
        tol = self.reorder_tolerance_s
        self._anomalies["duplicate"] += int(np.count_nonzero(d == 0))
        self._anomalies["gap"] += int(np.count_nonzero(d > 1.5 * dt))
        self._anomalies["out_of_order"] += int(np.count_nonzero((d < 0) & (d >= -tol)))
        reset_mask = d < -tol
        self._anomalies["clock_reset"] += int(np.count_nonzero(reset_mask))
        positions = sorted({int(i) + offset for i, v in enumerate(reset_mask) if v})
        boundary_reset = bool(positions and positions[0] == 0)
        cuts = [0] + [p for p in positions if 0 < p < n] + [n]
        parts = [(cuts[j], cuts[j + 1]) for j in range(len(cuts) - 1)]
        return boundary_reset, parts

    @staticmethod
    def _slice_chunk(chunk: StreamChunk, i0: int, i1: int) -> StreamChunk:
        """Column slice of a chunk; events stay on the windower globally."""
        fs = chunk.first_sequence
        return StreamChunk(
            data=chunk.data[:, i0:i1],
            timestamps=(
                chunk.timestamps[i0:i1] if chunk.timestamps is not None else None
            ),
            sampling_rate=chunk.sampling_rate,
            channel_names=list(chunk.channel_names),
            channel_types=list(chunk.channel_types),
            units=list(chunk.units),
            events=[],
            source_id=chunk.source_id,
            subject_id=chunk.subject_id,
            session_id=chunk.session_id,
            metadata=chunk.metadata,
            first_sequence=(fs + i0) if fs is not None else None,
            next_sequence=(fs + i1) if fs is not None else None,
        )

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

    @staticmethod
    def _chunk_seqs(chunk: StreamChunk, n: int) -> np.ndarray | None:
        """Per-column sequence numbers for a chunk, or None if unknown."""
        fs, ns = chunk.first_sequence, chunk.next_sequence
        if fs is None or ns is None or ns - fs != n or ns < fs:
            return None
        return np.arange(fs, ns, dtype=np.int64)

    def _seq_gap(self, part: StreamChunk) -> bool:
        """True when ``part``'s first sequence doesn't follow pending tail."""
        if self._seqs is None or self._seqs.size == 0 or part.first_sequence is None:
            return False
        return int(part.first_sequence) != int(self._seqs[-1]) + 1

    @staticmethod
    def _merge_seqs(a: np.ndarray | None, b: np.ndarray | None):
        if a is None or b is None:
            return None
        return np.concatenate([a, b])

    def _append(self, chunk: StreamChunk, mode: str) -> None:
        data = chunk.as_array()
        ts_arr = chunk.timestamps
        if ts_arr is not None:
            ts_arr = np.asarray(ts_arr, dtype=np.float64)
            if ts_arr.size != data.shape[1]:
                ts_arr = None
        seqs = self._chunk_seqs(chunk, data.shape[1])
        timed = mode == "timestamps" and ts_arr is not None
        if self._data is None:
            self._data, self._ts, self._seqs = data, ts_arr, seqs
            if timed:
                self._sort_pending()
        else:
            self._data = np.concatenate([self._data, data], axis=1)
            self._seqs = self._merge_seqs(self._seqs, seqs)
            if ts_arr is not None and self._ts is not None:
                self._ts = np.concatenate([self._ts, ts_arr])
                if timed:
                    self._sort_pending()
                else:
                    self._bad = None
            else:
                self._ts = None
                self._bad = None
        # bound memory
        if self._data.shape[1] > self._max_samples:
            excess = self._data.shape[1] - self._max_samples
            self._drop_front(excess)
            self._dropped += excess

    # -- timestamp mode --------------------------------------------------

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
            if self._seqs is not None:
                self._seqs = self._seqs[order]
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
        if self._seqs is not None:
            self._seqs = self._seqs[n:]
        if self._bad is not None:
            self._bad = self._bad[n:]
        if self._data.shape[1] == 0:
            self._data = None
            self._ts = None
            self._bad = None
            self._seqs = None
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
            dt = 1.0 / self.sfreq
            if i1 == i0:
                # span holds no samples: past the tail → wait for data;
                # inside a hole → the window can never be valid, skip it
                if i0 >= n:
                    break
                self._win_start_ts = start + self.hop_s
                continue
            # complete only when sample coverage actually spans the whole
            # window — a sample at/after `end` existing elsewhere is not
            # enough, and a leading hole is just as invalid as a trailing one
            covers_end = float(ts[i1 - 1]) + dt >= end
            leading_hole = float(ts[i0]) - start > 1.5 * dt
            if i1 == n and not covers_end:
                break  # buffer tail hasn't reached the window end yet
            has_hole = (not covers_end) or leading_hole
            has_bad = bool(
                i1 - i0 > 1 and self._bad is not None and self._bad[i0 : i1 - 1].any()
            )
            # implied-rate check runs on every due candidate, emitted or
            # not — drift is detected even inside gaps
            wts = self._ts[i0:i1]
            if wts.size > 1:
                span = float(wts[-1] - wts[0])
                if span > 0:
                    implied = (wts.size - 1) / span
                    if abs(implied - self.sfreq) / self.sfreq > 0.15:
                        self._anomalies["rate_change"] += 1
            emit = True
            if (has_hole or has_bad) and self.gap_policy != "allow":
                self._rejected += 1
                emit = False
            if emit:
                out.append(self._make_window(i0, i1))
            self._win_start_ts = start + self.hop_s
        if self.gap_policy == "split" and self._bad is not None and self._bad.any():
            # terminate the segment: drop everything before the first bad
            # interval's right-hand sample and realign the window grid —
            # only ever forward: windows past the gap may already be emitted
            b = int(np.argmax(self._bad)) + 1
            self._drop_front(b)
            if (
                self._ts is not None
                and self._ts.size
                and (
                    self._win_start_ts is None
                    or self._win_start_ts < float(self._ts[0])
                )
            ):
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
        meta = dict(t.metadata) if t else {}
        # §8 provenance: every window is traceable to its segment, the
        # sequence range it covers, and whether its timing was clean.
        meta["stream_segment"] = self._segment
        if self._seqs is not None:
            s = self._seqs[i0:i1]
            if s.size:
                meta["seq_min"] = int(s.min())
                meta["seq_max"] = int(s.max())
        if self._bad is not None:
            meta["timing_clean"] = not bool(
                i1 - i0 > 1 and self._bad[i0 : i1 - 1].any()
            )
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
            metadata=meta,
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
    # In-memory windows are shorter than the FIR filter design (e.g. the
    # 0.1 Hz highpass needs ~33 s); "drop" skips only the too-long filter
    # instead of raising. File inference is unaffected — its segments are
    # long enough that the setting never triggers. The extractor is a frozen
    # pydantic model shared by reference (``positions.neuro`` is the same
    # object), so mutate the instance in place rather than copying it.
    seen: set[int] = set()
    stack = [getattr(processor, "neuro", None), getattr(processor, "positions", None)]
    while stack:
        extractor = stack.pop()
        if extractor is None or id(extractor) in seen:
            continue
        seen.add(id(extractor))
        if getattr(extractor, "on_filter_too_long", None) == "raise":
            object.__setattr__(extractor, "on_filter_too_long", "drop")
        nested = getattr(extractor, "neuro", None)
        if nested is not None:
            stack.append(nested)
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
