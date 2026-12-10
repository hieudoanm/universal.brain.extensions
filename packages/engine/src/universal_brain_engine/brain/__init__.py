"""Spatial data: sensor positions in head coordinates for the 3D viewer.

Coordinates come straight from MNE's channel info (`loc[:3]`, metres, head
frame) — no transform is invented here. fs_LR/MNI surface loading is a later
phase and will go through nilearn/nibabel, never ad-hoc math.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from universal_brain_engine.datasets.recordings import _reader_for


def sensors(path: str, max_channels: int = 2000) -> dict[str, Any]:
    raw = _reader_for(Path(path))(path, preload=False)
    info = raw.info
    out = []
    for i, ch in enumerate(info["chs"][:max_channels]):
        loc = ch["loc"]
        pos = [float(loc[0]), float(loc[1]), float(loc[2])]
        # Zero position means "no digitized location" — keep the channel but
        # flag it so the viewer can dim it.
        has_pos = any(abs(v) > 1e-9 for v in pos)
        out.append(
            {
                "name": ch["ch_name"],
                "kind": ch["kind"],  # FIFFV_MEG_CH etc. as int; mapped client-side
                "coil_type": ch.get("coil_type", 0),
                "position": pos if has_pos else None,
                "bad": ch["ch_name"] in info["bads"],
            }
        )
    return {
        "path": path,
        "coordinate_frame": "head (MNE convention, metres)",
        "unit": "m",
        "n_channels": info["nchan"],
        "n_with_position": sum(1 for c in out if c["position"] is not None),
        "channels": out,
    }


def surfaces(mesh: str = "fsaverage5") -> dict[str, Any]:
    """fsaverage cortical meshes (pial + inflated) in head-frame metres.

    FreeSurfer coordinates are RAS in mm; MNE head frame is +x left,
    +y anterior, +z superior in metres — so x is negated and scaled.
    """
    import numpy as np
    from nilearn.datasets import fetch_surf_fsaverage
    from nilearn.surface import load_surf_mesh

    bunch = fetch_surf_fsaverage(mesh)
    out: dict[str, Any] = {}
    for hemi in ("left", "right"):
        for kind in ("pial", "infl"):
            key = f"{kind}_{hemi}"
            path = bunch.get(key)
            if path is None:
                continue
            coords, faces = load_surf_mesh(str(path))
            # RAS mm → MNE head metres (+x left): negate x, scale 1e-3.
            xyz = np.asarray(coords, dtype=np.float64) * np.array([-1e-3, 1e-3, 1e-3])
            out[key] = {
                "vertices": xyz.tolist(),
                "faces": np.asarray(faces, dtype=np.int32).tolist(),
            }
    return {
        "mesh": mesh,
        "coordinate_frame": "head (MNE convention, metres)",
        "unit": "m",
        "surfaces": out,
    }
