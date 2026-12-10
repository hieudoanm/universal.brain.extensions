"""Checkpoint download/status via huggingface_hub.

Weights live in the standard HF cache (~/.cache/huggingface/hub). We snapshot
the per-device encoder repos; `load_processor`/`load_encoder` reuse the same
cache, so a completed snapshot means inference won't re-download.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from .catalogue import SIZES

HF_ORG = "facebook"


def _repo(size: str) -> str:
    if size not in SIZES:
        raise ValueError(f"unknown model size '{size}'")
    return f"{HF_ORG}/universal-brain-{size}"


def _cache_dir(repo_id: str) -> Path:
    return (
        Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
        / "hub"
        / f"models--{repo_id.replace('/', '--')}"
    )


def _dir_size(path: Path) -> int:
    if not path.is_dir():
        return 0
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def status() -> dict[str, Any]:
    """Per-size download state measured from the local HF cache."""
    out = {}
    for size in SIZES:
        repo = _repo(size)
        cache = _cache_dir(repo)
        blobs = cache / "blobs"
        out[size] = {
            "repo": repo,
            "downloaded": (cache / "refs").is_dir() and any((cache / "refs").iterdir()),
            "size_bytes": _dir_size(blobs),
        }
    return {"models": out}


def download(size: str, progress_cb=None) -> dict[str, Any]:
    """Download all snapshots for a size.

    Progress is reported as downloaded cache bytes (total unknown until the
    repo manifest resolves), which is honest and simple.
    """
    import threading

    from huggingface_hub import snapshot_download

    repo = _repo(size)
    cache = _cache_dir(repo)
    stop = threading.Event()

    def poll() -> None:
        while not stop.wait(2.0):
            if progress_cb:
                progress_cb(repo, _dir_size(cache / "blobs"), None)

    if progress_cb:
        threading.Thread(target=poll, daemon=True).start()
    try:
        snapshot_download(repo)
    finally:
        stop.set()
    if progress_cb:
        progress_cb(repo, _dir_size(cache / "blobs"), None)
    return {"size": size, "repo": repo, "status": status()["models"][size]}
