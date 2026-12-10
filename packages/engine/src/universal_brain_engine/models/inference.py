"""Universal Brain inference: processor → encoder → embeddings.

Wraps the official `load_processor()` / `load_encoder()` APIs — no
preprocessing is reimplemented here.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from .catalogue import DEVICES, SIZES

# Loaded models are cached per (size, device); encoders are large, reloading
# per call would dominate runtime.
_processors: dict[tuple[str, str], Any] = {}
_encoders: dict[tuple[str, str], Any] = {}


def _get_processor(size: str, device: str):
    key = (size, device)
    if key not in _processors:
        from universal_brain import load_processor

        _processors[key] = load_processor(size, device=device)
    return _processors[key]


def _get_encoder(size: str, device: str):
    key = (size, device)
    if key not in _encoders:
        from universal_brain import load_encoder

        _encoders[key] = load_encoder(size, device=device)
    return _encoders[key]


def unload_all() -> None:
    _processors.clear()
    _encoders.clear()


def run_inference(
    recording_path: str,
    size: str,
    device: str,
    starts: list[float] | None = None,
    duration: float = 8.0,
    max_windows: int = 32,
    progress_cb: Callable[[str, float, str | None], None] | None = None,
) -> dict[str, Any]:
    """Extract token embeddings for a recording.

    Returns metadata + paths to .npy artefacts. Emits progress via progress_cb
    as (stage, fraction, detail).
    """
    if size not in SIZES:
        raise ValueError(f"unknown model size '{size}'")
    if device not in DEVICES:
        raise ValueError(f"unknown device '{device}' (expected one of {DEVICES})")

    path = Path(recording_path)
    if not path.is_file():
        raise FileNotFoundError(f"not a file: {recording_path}")

    # Default: evenly spaced windows across the recording, capped.
    if starts is None:
        from universal_brain_engine.datasets.recordings import _reader_for

        info_raw = _reader_for(path)(path, preload=False)
        total = info_raw.n_times / info_raw.info["sfreq"]
        n_win = max(1, min(max_windows, int(total // duration)))
        if n_win <= 1:
            starts = [0.0]
        else:
            span = max(0.0, total - duration)
            starts = [i * span / (n_win - 1) for i in range(n_win)]

    starts = starts[:max_windows]

    def prog(stage: str, frac: float, detail: str | None = None) -> None:
        if progress_cb:
            progress_cb(stage, frac, detail)

    prog("processor", 0.0, f"loading processor {size}/{device}")
    processor = _get_processor(size, device)

    prog("preprocess", 0.1, f"{len(starts)} windows × {duration}s")
    inputs = processor(str(path), starts=starts, duration=duration)

    prog("encoder", 0.4, f"loading encoder {size}/{device}")
    import torch

    encoder = _get_encoder(size, device)
    encoder_device = next(encoder.parameters()).device

    prog("inference", 0.6, "running encoder")
    with torch.no_grad():
        tokens = encoder(**inputs)
    if tokens.device != encoder_device:
        tokens = tokens.to("cpu")
    tokens_np = tokens.float().cpu().numpy()

    # Mean-pool tokens per window → (windows, token_dim). This is a simple
    # downstream operation, NOT a pretrained pooling head.
    pooled = tokens_np.mean(axis=1)

    out_dir = path.parent / "embeddings"
    out_dir.mkdir(exist_ok=True)
    stem = f"{path.stem}__{size}__{device}"
    tokens_path = out_dir / f"{stem}_tokens.npy"
    pooled_path = out_dir / f"{stem}_mean.npy"
    np.save(tokens_path, tokens_np.astype(np.float32))
    np.save(pooled_path, pooled.astype(np.float32))

    # Sidecar metadata so downstream experiments can align labels to windows.
    import json

    meta_path = out_dir / f"{stem}_meta.json"
    meta_path.write_text(
        json.dumps(
            {
                "recording": str(path),
                "model_size": size,
                "device": device,
                "starts": starts,
                "duration": duration,
                "windows": len(starts),
                "tokens_path": str(tokens_path),
                "pooled_path": str(pooled_path),
            },
            indent=2,
        )
    )

    prog("done", 1.0, str(out_dir))
    return {
        "recording": str(path),
        "model_size": size,
        "device": device,
        "windows": len(starts),
        "starts_s": starts,
        "window_duration_s": duration,
        "tokens_shape": list(tokens_np.shape),
        "token_dim": int(tokens_np.shape[-1]),
        "pooled_shape": list(pooled.shape),
        "dtype": "float32",
        "compute_device": str(encoder_device),
        "torch_version": torch.__version__,
        "tokens_path": str(tokens_path),
        "pooled_path": str(pooled_path),
        "meta_path": str(meta_path),
    }
