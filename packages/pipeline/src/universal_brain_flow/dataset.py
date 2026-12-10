"""Dataset abstraction: a recording file plus its metadata."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from universal_brain_engine.datasets import recordings

_CHUNK = 1 << 20


def checksum(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(_CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class Dataset:
    path: str
    info: dict[str, Any] = field(default_factory=dict)
    validation: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def open(cls, path: str | Path, *, checksum_file: bool = False) -> Dataset:
        p = str(path)
        try:
            info = recordings.inspect(p)
        except Exception:  # noqa: BLE001 — inspect raises on any unreadable file
            info = {}
        ds = cls(path=p, info=info)
        ds.validation = recordings.validate(p)
        if checksum_file:
            ds.info["sha256"] = checksum(p)
        return ds

    @property
    def name(self) -> str:
        return Path(self.path).name

    @property
    def valid(self) -> bool:
        return bool(self.validation.get("valid"))
