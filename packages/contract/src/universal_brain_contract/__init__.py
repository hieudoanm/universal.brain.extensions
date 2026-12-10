"""Shared neural-data contract for Universal Brain Extensions.

Single source of truth for the typed representation that flows between
acquisition adapters, the engine and the pipeline (PROMPT.md §3).

Conventions
-----------
- ``StreamChunk.data`` is always ``(channels, samples)`` float32 — the same
  layout every adapter already produces. Models that need another layout get
  an explicit conversion via :meth:`StreamChunk.as_array`, never an implicit
  one.
- ``timestamps`` are seconds on the source's own clock (LSL high-resolution
  time, board sample clock, …). The origin is arbitrary but consistent within
  a chunk; ``None`` means the source provides no timing (e.g. BrainFlow).
- ``sampling_rate`` is the nominal rate in Hz, or ``None`` when unknown —
  adapters must not fabricate one (an LSL stream may report ``nominal_srate=0``).
- ``channel_names``/``channel_types``/``units`` are parallel to ``data`` rows.
  An empty list means "unknown", not "zero channels"; a non-empty list must
  match ``n_channels`` exactly.
- ``channel_types`` uses MNE-style labels (``eeg``, ``emg``, ``ecg``, ``stim``,
  ``eog``, ``misc``, …); ``""`` means the source does not identify the type.
- ``units`` entries are physical units (``"V"``, ``"T"``, …) or ``None``.
- ``events`` are point or interval markers in the same time base as
  ``timestamps`` (seconds). ``duration == 0`` marks a point event.
- ``subject_id``/``session_id``/``source_id`` are opaque identifiers for
  grouping and provenance; ``None`` means the source cannot provide them.
- ``first_sequence``/``next_sequence`` are the consumer-cursor sequence
  numbers covering ``data`` (``next_sequence`` exclusive), when the chunk
  came from an incremental read. ``None`` means unknown — file recordings
  and snapshot reads have no sequence.
- Missing metadata is preserved as missing — never fabricated.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .buffer import CursorRead, RingBuffer, StreamResetError

__all__ = [
    "CursorRead",
    "Event",
    "RingBuffer",
    "StreamChunk",
    "StreamRead",
    "StreamResetError",
]
__version__ = "0.0.1"


@dataclass
class Event:
    """A point or interval marker on a chunk's time base (seconds).

    ``id`` is a stable identifier assigned at ingestion — it survives
    clock correction, coordination, window assignment and provenance
    export, so two distinct events with identical payloads and onsets are
    never merged. ``None`` means the source provides no identity.
    """

    onset: float
    duration: float = 0.0
    label: str = ""
    id: str | None = None

    def __post_init__(self) -> None:
        self.onset = float(self.onset)
        self.duration = float(self.duration)
        self.label = str(self.label)
        self.id = None if self.id is None else str(self.id)

    @property
    def offset(self) -> float:
        return self.onset + self.duration


@dataclass
class StreamChunk:
    """One window of neural data plus everything needed to interpret it."""

    data: np.ndarray
    timestamps: np.ndarray | None = None
    sampling_rate: float | None = None
    channel_names: list[str] = field(default_factory=list)
    channel_types: list[str] = field(default_factory=list)
    units: list[str | None] = field(default_factory=list)
    events: list[Event] = field(default_factory=list)
    source_id: str = ""
    subject_id: str | None = None
    session_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    first_sequence: int | None = None
    next_sequence: int | None = None

    # -- derived ---------------------------------------------------------

    @property
    def n_channels(self) -> int:
        return int(self.data.shape[0]) if self.data.ndim == 2 else 0

    @property
    def n_samples(self) -> int:
        return int(self.data.shape[1]) if self.data.ndim == 2 else 0

    @property
    def duration_s(self) -> float | None:
        if self.sampling_rate:
            return self.n_samples / self.sampling_rate
        if self.timestamps is not None and self.n_samples > 1:
            return float(self.timestamps[-1] - self.timestamps[0])
        return None

    def as_array(self) -> np.ndarray:
        """Explicit conversion for consumers that need a plain ndarray."""
        return np.asarray(self.data, dtype=np.float32)

    # -- validation ------------------------------------------------------

    def validate(self) -> list[str]:
        """Return a list of problems; empty means the chunk is well-formed.

        Checks dimensionality, channel-metadata consistency, timestamp
        length/monotonicity, sampling-rate validity, finite samples,
        empty data and event sanity. Callers decide whether problems are
        fatal — adapters should construct valid chunks, consumers may
        tolerate warnings.
        """
        problems: list[str] = []
        data = np.asarray(self.data)
        if data.ndim != 2:
            problems.append(
                f"data must be 2-D (channels, samples), got shape {data.shape}"
            )
            return problems  # downstream checks need a 2-D array
        if data.size == 0:
            problems.append("data is empty (0 channels or 0 samples)")
        n_ch = data.shape[0]
        for name, seq in (
            ("channel_names", self.channel_names),
            ("channel_types", self.channel_types),
            ("units", self.units),
        ):
            if seq and len(seq) != n_ch:
                problems.append(
                    f"{name} has {len(seq)} entries but data has {n_ch} channels"
                )
        if self.sampling_rate is not None and not (
            np.isfinite(self.sampling_rate) and self.sampling_rate > 0
        ):
            problems.append(
                f"sampling_rate must be > 0 or None, got {self.sampling_rate}"
            )
        if self.timestamps is not None:
            ts = np.asarray(self.timestamps)
            if ts.shape != (data.shape[1],):
                problems.append(
                    f"timestamps length {ts.size} != n_samples {data.shape[1]}"
                )
            else:
                if not np.all(np.isfinite(ts)):
                    problems.append("timestamps contain non-finite values")
                if ts.size > 1 and np.any(np.diff(ts) < 0):
                    problems.append("timestamps are not monotonically non-decreasing")
        if data.size and not np.all(np.isfinite(data)):
            problems.append("data contains non-finite samples (NaN/inf)")
        for i, ev in enumerate(self.events):
            if not np.isfinite(ev.onset):
                problems.append(f"events[{i}].onset is not finite")
            if not np.isfinite(ev.duration) or ev.duration < 0:
                problems.append(f"events[{i}].duration must be >= 0, got {ev.duration}")
        return problems


@dataclass
class StreamRead:
    """Result of an incremental ``read_new`` — chunk plus sequence bookkeeping.

    ``first_sequence``/``next_sequence`` are absolute sample indices on the
    source's sequence space: the consumer's next ``read_new`` continues at
    ``next_sequence``. ``dropped_samples > 0`` or ``contiguous=False`` means
    samples were lost to buffer overflow between reads — the gap is
    reported, never silently bridged.
    """

    chunk: StreamChunk
    first_sequence: int
    next_sequence: int
    dropped_samples: int = 0
    contiguous: bool = True
