"""Fetch public neuroscience datasets via MNE's dataset fetchers.

Each entry maps a short name to an ``mne.datasets`` fetcher returning a
local directory (or file) path. Datasets are downloaded once into the
MNE data dir and reused.
"""

from __future__ import annotations

from typing import Any

import mne

_FETCHERS = {
    "sample": lambda **kw: mne.datasets.sample.data_path(**kw),
    "eegbci": lambda **kw: mne.datasets.eegbci.data_path(url="auto", **kw),
    "sleep_physionet_temazepam": lambda **kw: (
        mne.datasets.sleep_physionet.temazepam.data_path(url="auto", **kw)
    ),
    "fnirs_motor": lambda **kw: mne.datasets.fnirs_motor.data_path(**kw),
    "phantom_kit": lambda **kw: mne.datasets.phantom_kit.data_path(**kw),
    "ssvep": lambda **kw: mne.datasets.ssvep.data_path(**kw),
}


def available() -> list[str]:
    return sorted(_FETCHERS)


def fetch(name: str, **kwargs: Any) -> dict[str, Any]:
    """Download (if needed) a public dataset; returns its local path."""
    fn = _FETCHERS.get(name)
    if fn is None:
        raise ValueError(
            f"unknown dataset '{name}' (available: {', '.join(available())})"
        )
    path = fn(**kwargs)
    return {"dataset": name, "path": str(path)}
