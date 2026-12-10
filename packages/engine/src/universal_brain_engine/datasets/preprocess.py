"""Recording preprocessing: crop / filter / resample / interpolate bads.

Writes a NEW recording next to the output path — raw inputs are never
modified. Only MNE-readable formats are supported; image formats are
rejected.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from . import recordings


def run(
    path: str,
    out_path: str,
    *,
    lowpass: float | None = None,
    highpass: float | None = None,
    resample: float | None = None,
    tmin: float | None = None,
    tmax: float | None = None,
    interpolate_bads: bool = False,
    cancel_cb: Any = None,
) -> dict[str, Any]:
    info = recordings.inspect(path)
    if info.get("kind") not in (None, "timeseries"):
        raise ValueError("preprocessing only supports MNE timeseries recordings")
    raw = recordings._reader_for(Path(path))(path, preload=True)
    if cancel_cb:
        cancel_cb()
    if interpolate_bads:
        raw.interpolate_bads(reset_bads=True)
    if cancel_cb:
        cancel_cb()
    if highpass is not None or lowpass is not None:
        raw.filter(l_freq=highpass, h_freq=lowpass)
    if resample is not None and abs(resample - raw.info["sfreq"]) > 1e-6:
        raw.resample(resample)
    if tmin is not None or tmax is not None:
        crop_kw = {
            k: v for k, v in {"tmin": tmin, "tmax": tmax}.items() if v is not None
        }
        raw.crop(**crop_kw)
    if cancel_cb:
        cancel_cb()

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.suffix.lower() != ".fif":
        out = out.with_suffix(".fif")
    raw.save(str(out), overwrite=True)

    after = recordings.inspect(str(out))
    return {
        "input": str(path),
        "output": str(out),
        "operations": {
            "highpass": highpass,
            "lowpass": lowpass,
            "resample": resample,
            "tmin": tmin,
            "tmax": tmax,
            "interpolate_bads": interpolate_bads,
        },
        "info": {
            "sfreq": after.get("sfreq"),
            "n_channels": after.get("n_channels"),
            "duration_s": after.get("duration_s"),
            "size_bytes": after.get("size_bytes"),
        },
    }
