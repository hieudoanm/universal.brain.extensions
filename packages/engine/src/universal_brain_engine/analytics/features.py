"""Classical feature extraction: bandpower windows from a recording.

Produces a windows × features matrix saved as ``.npy`` — a second
"model" alongside Universal Brain embeddings for downstream experiments.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from universal_brain_engine.datasets import recordings

DEFAULT_BANDS: dict[str, tuple[float, float]] = {
    "delta": (1.0, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
    "gamma": (30.0, 45.0),
}


def bandpower(
    path: str,
    out_dir: str,
    *,
    window_s: float = 4.0,
    bands: dict[str, tuple[float, float]] | None = None,
    max_windows: int | None = None,
) -> dict[str, Any]:
    """Log bandpower per channel per window → ``<stem>_bandpower.npy``."""
    bands = bands or DEFAULT_BANDS
    info = recordings.inspect(path)
    if info.get("kind") not in (None, "timeseries"):
        raise ValueError("bandpower only supports MNE timeseries recordings")

    raw = recordings._reader_for(Path(path))(path, preload=True)
    sfreq = float(raw.info["sfreq"])
    win = int(window_s * sfreq)
    data = raw.get_data()  # channels × times
    n_win = data.shape[1] // win
    if max_windows:
        n_win = min(n_win, max_windows)
    if n_win == 0:
        raise ValueError("recording shorter than one window")

    freqs = np.fft.rfftfreq(win, d=1.0 / sfreq)
    cols = []
    names = []
    ch_names = list(raw.ch_names)
    for lo, hi in bands.values():
        mask = (freqs >= lo) & (freqs < hi)
        cols.append(mask)
        names.append(f"{lo}-{hi}Hz")
    band_names = list(bands)

    feats = np.empty((n_win, len(ch_names) * len(band_names)), dtype=np.float32)
    for w in range(n_win):
        seg = data[:, w * win : (w + 1) * win]
        spec = np.abs(np.fft.rfft(seg, axis=1)) ** 2 / win
        row = []
        for mask in cols:
            bp = spec[:, mask].sum(axis=1)
            row.append(np.log10(bp + 1e-12))
        # interleave per band across channels: ch0 band0..k, ch1 band0..k…
        feats[w] = np.stack(row, axis=1).reshape(-1)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = Path(path).name.rsplit(".", 1)[0]
    npy = out / f"{stem}_bandpower.npy"
    np.save(npy, feats)
    meta = {
        "recording": str(path),
        "window_s": window_s,
        "sfreq": sfreq,
        "bands": {k: list(v) for k, v in bands.items()},
        "n_windows": n_win,
        "n_channels": len(ch_names),
        "channel_names": ch_names,
        "feature_names": [f"{ch}_{b}" for ch in ch_names for b in band_names],
        "npy_path": str(npy),
    }
    (out / f"{stem}_bandpower_meta.json").write_text(json.dumps(meta, indent=2))
    return {
        "npy_path": str(npy),
        "meta_path": str(out / f"{stem}_bandpower_meta.json"),
        "shape": list(feats.shape),
        "n_windows": n_win,
    }
