"""Recording import, inspection and preview via MNE-Python.

All heavy lifting (format detection, channel handling, units) is delegated to
MNE — this module only adapts its API to the worker's JSON protocol and writes
large numeric payloads to ``.npy`` files instead of JSON.
"""

from __future__ import annotations

import json
import shutil
import tempfile
import uuid
from pathlib import Path
from typing import Any

import mne
import numpy as np
from universal_brain_contract import Event, StreamChunk

mne.set_log_level("ERROR")

# Extension → MNE reader. CIFTI/NIfTI/SNIRF handled where MNE supports them.
_READERS = {
    ".fif": mne.io.read_raw_fif,
    ".edf": mne.io.read_raw_edf,
    ".bdf": mne.io.read_raw_edf,
    ".vhdr": mne.io.read_raw_brainvision,
    ".set": mne.io.read_raw_eeglab,
    ".snirf": mne.io.read_raw_snirf,
}

SUPPORTED_EXTENSIONS = sorted(_READERS)

# NIfTI/CIFTI handled via nibabel — image/statistic formats, not MNE raw.
_CIFTI_TS = (".dtseries.nii", ".dtseries.nii.gz")
_CIFTI_SCALAR = (
    ".dscalar.nii",
    ".dconn.nii",
    ".dlabel.nii",
    ".thickness.nii",
    ".thickness.nii.gz",
)
_NIFTI = (".nii", ".nii.gz")


def _image_kind(path: Path) -> str | None:
    name = path.name.lower()
    if name.endswith(_CIFTI_TS):
        return "cifti-timeseries"
    if name.endswith(_CIFTI_SCALAR):
        return "cifti-scalar"
    if name.endswith(_NIFTI):
        return "nifti"
    return None


def _is_supported(path: Path) -> bool:
    return path.suffix.lower() in _READERS or _image_kind(path) is not None


def _format_of(path: Path) -> str:
    name = path.name.lower()
    for suf in (
        ".dtseries.nii.gz",
        ".dtseries.nii",
        ".dscalar.nii",
        ".dconn.nii",
        ".dlabel.nii",
        ".thickness.nii.gz",
        ".thickness.nii",
        ".nii.gz",
        ".nii",
    ):
        if name.endswith(suf):
            return suf.lstrip(".")
    return path.suffix.lower().lstrip(".")


def _reader_for(path: Path):
    reader = _READERS.get(path.suffix.lower())
    if reader is None:
        raise ValueError(
            f"unsupported recording format '{path.suffix}'. "
            f"Supported: {', '.join(SUPPORTED_EXTENSIONS)} + NIfTI/CIFTI"
        )
    return reader


# MNE channel-type groups → UB device modality (best effort; the user picks
# the model device explicitly, this is only a consistency hint).
_MODALITY_TYPES = {
    "meg": {"mag", "grad", "ref_meg", "misc", "cytomag"},
    "fnirs": {
        "fnirs_cw_amplitude",
        "fnirs_fd_ac_amplitude",
        "fnirs_fd_phase",
        "fnirs_td_gated_amplitude",
        "fnirs_td_moments_intensity",
        "fnirs_td_moments_mean",
        "fnirs_td_moments_variance",
        "fnirs_od",
        "hbo",
        "hbr",
    },
    "ieeg": {"seeg", "ecog", "dbs", "sdb", "dipole", "exci", "ieeg"},
}


def modality_of(path: str | Path) -> str | None:
    """Best-effort UB modality for a recording file, or None if unknown.

    Image formats (NIfTI/CIFTI) are fMRI. MNE files are classified by
    channel types; anything unrecognized falls back to ``"eeg"`` only when
    EEG channels are actually present, else ``None``.
    """
    p = Path(path)
    if _image_kind(p) is not None:
        return "fmri"
    if p.suffix.lower() not in _READERS:
        return None
    try:
        raw = _reader_for(p)(p, preload=False)
        types = {t.lower() for t in raw.get_channel_types()}
    except Exception:  # noqa: BLE001 - unreadable file → unknown modality
        return None
    for modality, wanted in _MODALITY_TYPES.items():
        if types & wanted:
            return modality
    return "eeg" if "eeg" in types else None


def list_recordings(project_root: str) -> list[dict[str, Any]]:
    """Scan a project's recordings/ and datasets/ dirs for importable files."""
    root = Path(project_root)
    out: list[dict[str, Any]] = []
    for sub in ("recordings", "datasets"):
        base = root / sub
        if not base.is_dir():
            continue
        for f in sorted(base.rglob("*")):
            if f.is_file() and _is_supported(f):
                out.append(
                    {
                        "path": str(f),
                        "name": f.name,
                        "size_bytes": f.stat().st_size,
                        "format": _format_of(f),
                        "relative": str(f.relative_to(root)),
                    }
                )
    return out


def import_file(project_root: str, source_path: str) -> dict[str, Any]:
    """Copy an external recording into <project>/recordings/ and index it."""
    src = Path(source_path)
    if not src.is_file():
        raise FileNotFoundError(f"not a file: {source_path}")
    if not _is_supported(src):
        raise ValueError(f"unsupported format '{src.suffix}'")

    root = Path(project_root)
    dest_dir = root / "recordings"
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / src.name
    n = 1
    while dest.exists() and dest != src:
        dest = dest_dir / f"{src.stem}_{n}{src.suffix}"
        n += 1
    if src.resolve() != dest.resolve():
        shutil.copy2(src, dest)

    index_path = root / "recordings" / "index.json"
    try:
        index = json.loads(index_path.read_text())
    except OSError, json.JSONDecodeError:
        index = {"recordings": []}
    entry = {
        "path": str(dest),
        "name": dest.name,
        "size_bytes": dest.stat().st_size,
        "format": _format_of(dest),
        "imported_from": str(src),
    }
    index["recordings"] = [
        r for r in index.get("recordings", []) if r.get("path") != entry["path"]
    ]
    index["recordings"].append(entry)
    index_path.write_text(json.dumps(index, indent=2))
    return entry


def inspect(path: str) -> dict[str, Any]:
    """Return recording metadata without loading the data."""
    p = Path(path)
    kind = _image_kind(p)
    if kind:
        return _inspect_image(p, kind)
    raw = _reader_for(p)(p, preload=False)
    info = raw.info

    type_counts: dict[str, int] = {}
    for t in info.get_channel_types():
        type_counts[t] = type_counts.get(t, 0) + 1

    # FIFF unit codes for the common physiological units; anything else is
    # reported as its raw code rather than guessed.
    unit_labels = {107: "V", 112: "T", 4: "A"}
    unit_counts: dict[str, int] = {}
    for ch in info["chs"]:
        label = unit_labels.get(int(ch.get("unit", -1)), str(ch.get("unit")))
        unit_counts[label] = unit_counts.get(label, 0) + 1

    annotations = [
        {"onset": float(onset), "duration": float(duration), "description": desc}
        for onset, duration, desc in zip(
            raw.annotations.onset,
            raw.annotations.duration,
            raw.annotations.description,
            strict=True,
        )
    ][:500]

    return {
        "path": str(p),
        "name": p.name,
        "format": _format_of(p),
        "sfreq": info["sfreq"],
        "n_times": raw.n_times,
        "duration_s": raw.n_times / info["sfreq"],
        "n_channels": info["nchan"],
        "channel_names": list(info["ch_names"]),
        "channel_types": type_counts,
        "channel_units": unit_counts,
        "n_annotations": len(raw.annotations),
        "annotations": annotations,
        "bads": list(info["bads"]),
        "meas_date": str(info["meas_date"]),
        "description": info["description"],
        "highpass": info["highpass"],
        "lowpass": info["lowpass"],
        "size_bytes": p.stat().st_size,
    }


def preview(
    path: str,
    channel_names: list[str] | None = None,
    t_start: float = 0.0,
    t_end: float | None = None,
    max_samples: int = 4000,
) -> dict[str, Any]:
    """Decimated signal preview written to a .npy file.

    Returns the file path and metadata; the frontend reads the binary via the
    ``read_binary_file`` Tauri command and parses the npy header itself.
    """
    p = Path(path)
    kind = _image_kind(p)
    if kind:
        return _preview_image(p, kind, t_start=t_start, max_samples=max_samples)
    raw = _reader_for(p)(p, preload=False)
    sfreq = raw.info["sfreq"]

    if channel_names:
        raw.pick(channel_names)
    raw.crop(tmin=t_start, tmax=t_end)
    raw.load_data()

    data = raw.get_data()  # (n_channels, n_times), Volts/Tesla/… per MNE units
    step = max(1, int(np.ceil(data.shape[1] / max_samples)))
    thinned = data[:, ::step]
    sfreq_eff = sfreq / step

    cache = Path(tempfile.gettempdir()) / "ubx-previews"
    cache.mkdir(exist_ok=True)
    out = cache / f"preview_{uuid.uuid4().hex}.npy"
    np.save(out, thinned.astype("<f4"))

    return {
        "npy_path": str(out),
        "shape": list(thinned.shape),
        "sfreq": sfreq_eff,
        "original_sfreq": sfreq,
        "decimation": step,
        "t_start": t_start,
        "duration_s": thinned.shape[1] / sfreq_eff if sfreq_eff else 0.0,
        "channel_names": list(raw.ch_names),
        "bads": list(raw.info["bads"]),
        "units": raw.get_channel_types()[0] if raw.ch_names else "",
    }


# ---- NIfTI / CIFTI (nibabel) ----


def _cifti_axes(img) -> tuple[int | None, int | None]:
    """Return ``(node_dim, time_dim)`` — CIFTI axis order is not fixed.

    Files may store ``(nodes, time)`` or ``(time, nodes)`` depending on the
    header axis order; consumers must not assume dim 0 is nodes.
    """
    from nibabel.cifti2.cifti2_axes import BrainModelAxis, SeriesAxis

    try:
        axes = [img.header.get_axis(i) for i in range(len(img.shape))]
    except Exception:  # noqa: BLE001
        return None, None
    node_dim = time_dim = None
    for i, ax in enumerate(axes):
        if isinstance(ax, BrainModelAxis):
            node_dim = i
        elif isinstance(ax, SeriesAxis):
            time_dim = i
    return node_dim, time_dim


def _cifti_time_sfreq(img) -> tuple[float | None, int]:
    """Return (sfreq, n_timepoints) from a CIFTI-2 timeseries axis."""
    _node_dim, time_dim = _cifti_axes(img)
    if time_dim is None:
        return None, 0
    try:
        axis = img.header.get_axis(time_dim)
    except Exception:  # noqa: BLE001
        return None, 0
    n = getattr(axis, "size", 0) or 0
    step = getattr(axis, "step", None)
    if step is None:
        return None, int(n)
    unit = (getattr(axis, "unit", "SECOND") or "SECOND").lower()
    sfreq = float(step) if "hertz" in unit else (1.0 / float(step) if step else None)
    return sfreq, int(n)


def _inspect_image(p: Path, kind: str) -> dict[str, Any]:
    import nibabel as nib

    base = {
        "path": str(p),
        "name": p.name,
        "format": _format_of(p),
        "kind": kind,
        "bads": [],
        "meas_date": "",
        "description": "",
        "highpass": 0,
        "lowpass": 0,
        "size_bytes": p.stat().st_size,
    }
    if kind == "nifti":
        img = nib.load(str(p))
        shape = [int(d) for d in img.shape]
        is4d = img.ndim == 4
        tr = float(img.header.get_zooms()[3]) if is4d else 0.0
        sfreq = 1.0 / tr if tr and tr > 0 else None
        n_times = shape[3] if is4d else 0
        return {
            **base,
            "sfreq": sfreq,
            "n_times": n_times,
            "duration_s": n_times * tr if is4d else 0.0,
            "n_channels": 1 if is4d else 0,
            "channel_names": ["mean_signal"] if is4d else [],
            "channel_types": {"volume_timeseries": 1} if is4d else {"volume": 1},
            "shape": shape,
            "zooms": [float(z) for z in img.header.get_zooms()],
        }
    if kind == "cifti-timeseries":
        from nibabel.cifti2 import Cifti2Image

        img = Cifti2Image.from_filename(str(p))
        node_dim, _td = _cifti_axes(img)
        n_nodes = (
            int(img.shape[node_dim])
            if node_dim is not None and node_dim < len(img.shape)
            else 0
        )
        sfreq, n_times = _cifti_time_sfreq(img)
        tr = 1.0 / sfreq if sfreq else 0.0
        return {
            **base,
            "sfreq": sfreq,
            "n_times": n_times,
            "duration_s": n_times * tr if sfreq else 0.0,
            "n_channels": n_nodes,
            "channel_names": [],  # node names are per-vertex; too many to list
            "channel_types": {"cifti": n_nodes},
            "shape": [int(d) for d in img.shape],
        }
    # cifti-scalar: no time axis
    return {
        **base,
        "sfreq": None,
        "n_times": 0,
        "duration_s": 0.0,
        "n_channels": 0,
        "channel_names": [],
        "channel_types": {"cifti_scalar": 1},
        "shape": [],
    }


def _preview_image(
    p: Path,
    kind: str,
    t_start: float = 0.0,
    max_samples: int = 4000,
) -> dict[str, Any]:
    """NIfTI 4D → spatial-mean timecourse; CIFTI dtseries → node×time matrix."""
    import nibabel as nib

    if kind == "nifti":
        img = nib.load(str(p))
        if img.ndim != 4:
            raise ValueError("only 4D NIfTI timeseries can be previewed")
        tr = float(img.header.get_zooms()[3])
        if not tr or tr <= 0:
            raise ValueError("NIfTI has no valid TR (pixdim[4])")
        sfreq = 1.0 / tr
        data = np.asarray(img.dataobj, dtype=np.float64)
        ts = data.mean(axis=(0, 1, 2))  # (T,)
        arr = ts[None, :]
        names = ["mean_signal"]
    elif kind == "cifti-timeseries":
        from nibabel.cifti2 import Cifti2Image

        img = Cifti2Image.from_filename(str(p))
        sfreq, _n_times = _cifti_time_sfreq(img)
        if not sfreq:
            raise ValueError("CIFTI timeseries has no valid time step")
        node_dim, time_dim = _cifti_axes(img)
        data = np.asarray(img.dataobj, dtype=np.float64)
        # Normalise to (nodes, time) regardless of on-disk axis order.
        if time_dim == 0 and node_dim == 1:
            data = data.T
        # Cap nodes so the trace stays readable; time decimation below.
        max_nodes = 512
        if data.shape[0] > max_nodes:
            idx = np.linspace(0, data.shape[0] - 1, max_nodes).astype(int)
            data = data[idx]
        arr = data
        names = [f"node_{i}" for i in range(arr.shape[0])]
    else:
        raise ValueError(f"{kind} has no timeseries preview")

    # Crop in time then decimate to max_samples.
    sfreq_eff = sfreq
    start_idx = int(t_start * sfreq)
    arr = arr[:, start_idx:]
    step = max(1, int(np.ceil(arr.shape[1] / max_samples)))
    out = arr[:, ::step].astype("<f4")
    sfreq_eff = sfreq / step

    cache = Path(tempfile.gettempdir()) / "ubx-previews"
    cache.mkdir(exist_ok=True)
    f = cache / f"preview_{uuid.uuid4().hex}.npy"
    np.save(f, out)

    return {
        "npy_path": str(f),
        "shape": list(out.shape),
        "sfreq": sfreq_eff,
        "original_sfreq": sfreq,
        "decimation": step,
        "t_start": t_start,
        "duration_s": out.shape[1] / sfreq_eff if sfreq_eff else 0.0,
        "channel_names": names[: out.shape[0]],
        "bads": [],
        "units": "a.u.",
    }


# FIFF unit codes for the common physiological units (see inspect()).
_UNIT_LABELS = {107: "V", 112: "T", 4: "A"}


def read_chunk(
    path: str,
    t_start: float = 0.0,
    t_end: float | None = None,
) -> StreamChunk:
    """Load a recording file into a typed :class:`StreamChunk`.

    This is the recording-reader side of the shared neural-data contract
    (``universal_brain_contract``): channel names/types/units, timestamps
    and annotations survive instead of collapsing to a bare ndarray.

    Only MNE-readable formats are supported — NIfTI/CIFTI image formats are
    not channel/time-series data in the EEG sense and raise ``ValueError``.

    - ``data`` is ``(channels, samples)`` float32 in MNE's native units
      (Volts for EEG, Tesla for MEG, …); ``units`` reports the unit per
      channel where the FIFF unit code is known, else ``None``.
    - ``timestamps`` are seconds relative to the first sample of the
      (possibly cropped) window — the same convention as ``raw.times``.
    - ``events`` come from MNE annotations; ``duration == 0`` is a point
      event, ``duration > 0`` an interval.
    - ``subject_id``/``session_id`` are populated from the recording's
      subject info / file stem when available.
    """
    p = Path(path)
    if _image_kind(p) is not None:
        raise ValueError(
            f"{p.name}: image formats (NIfTI/CIFTI) have no channel "
            "timeseries contract — use inspect()/preview() instead"
        )
    raw = _reader_for(p)(p, preload=True)
    if t_start or t_end is not None:
        raw.crop(tmin=t_start, tmax=t_end)

    info = raw.info
    units: list[str | None] = []
    for ch in info["chs"]:
        code = int(ch.get("unit", -1))
        units.append(_UNIT_LABELS.get(code))

    meas_date = info.get("meas_date")
    subject = getattr(meas_date, "subject_info", None) if meas_date else None
    subject_id = getattr(subject, "subject_id", None) or None
    session_id = getattr(subject, "session_id", None) or None

    # MNE annotation onsets are absolute recording time; raw.times is
    # window-relative — shift events onto the chunk's time base.
    t0 = float(getattr(raw, "first_time", 0.0) or 0.0)
    events = [
        Event(
            onset=float(onset) - t0,
            duration=float(dur),
            label=str(desc),
        )
        for onset, dur, desc in zip(
            raw.annotations.onset,
            raw.annotations.duration,
            raw.annotations.description,
            strict=True,
        )
    ]

    return StreamChunk(
        data=np.asarray(raw.get_data(), dtype=np.float32),
        timestamps=np.asarray(raw.times, dtype=np.float64),
        sampling_rate=float(info["sfreq"]),
        channel_names=list(info["ch_names"]),
        channel_types=[t.lower() for t in raw.get_channel_types()],
        units=units,
        events=events,
        source_id=p.name,
        subject_id=subject_id,
        session_id=session_id,
        metadata={
            "format": _format_of(p),
            "meas_date": str(meas_date) if meas_date else None,
            "description": info.get("description") or "",
            "bads": list(info["bads"]),
            "highpass": info.get("highpass"),
            "lowpass": info.get("lowpass"),
        },
    )


def validate(path: str) -> dict[str, Any]:
    """Dataset validation: readable, supported, sane metadata.

    Returns a report; never modifies the recording. ``valid`` is False only
    for hard failures (unreadable/unsupported); metadata oddities are
    warnings so users can still inspect them.
    """
    p = Path(path)
    errors: list[str] = []
    warnings: list[str] = []
    if not p.is_file():
        return {
            "path": str(p),
            "valid": False,
            "errors": [f"not a file: {p}"],
            "warnings": [],
            "info": None,
        }
    kind = _image_kind(p)
    if kind is None and p.suffix.lower() not in _READERS:
        return {
            "path": str(p),
            "valid": False,
            "errors": [f"unsupported format '{p.suffix}'"],
            "warnings": [],
            "info": None,
        }

    try:
        info = inspect(str(p))
    except Exception as exc:  # noqa: BLE001 — report, don't crash
        return {
            "path": str(p),
            "valid": False,
            "errors": [f"{type(exc).__name__}: {exc}"],
            "warnings": [],
            "info": None,
        }

    if kind in (None, "timeseries"):
        if not info.get("sfreq") or info["sfreq"] <= 0:
            errors.append("invalid sampling frequency")
        if info.get("n_channels", 0) <= 0:
            errors.append("no channels found")
        if info.get("duration_s", 0) <= 0:
            errors.append("zero-duration recording")
        n_bads = len(info.get("bads") or [])
        if n_bads:
            warnings.append(f"{n_bads} bad channel(s) marked")
        if info.get("n_channels") and n_bads / info["n_channels"] > 0.2:
            warnings.append(">20% of channels marked bad")
    elif kind == "cifti-timeseries":
        if not info.get("sfreq"):
            warnings.append("no valid CIFTI time step; sfreq unknown")
    else:  # scalar maps have no timeseries — informational only
        warnings.append("scalar map: no timeseries to analyse")

    return {
        "path": str(p),
        "valid": not errors,
        "errors": errors,
        "warnings": warnings,
        "info": {
            "format": info.get("format"),
            "kind": info.get("kind"),
            "sfreq": info.get("sfreq"),
            "n_channels": info.get("n_channels"),
            "duration_s": info.get("duration_s"),
            "size_bytes": info.get("size_bytes"),
        },
    }
