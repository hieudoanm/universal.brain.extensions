"""Universal Brain inference: processor → encoder → embeddings.

Wraps the official `load_processor()` / `load_encoder()` APIs — no
preprocessing is reimplemented here.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from .catalogue import DEVICES, MODALITIES, SIZES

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


def _recording_duration_s(path: Path) -> float:
    """Total duration in seconds for MNE raw *and* NIfTI/CIFTI images."""
    from universal_brain_engine.datasets import recordings

    kind = recordings._image_kind(path)
    if kind is None:
        raw = recordings._reader_for(path)(path, preload=False)
        return raw.n_times / raw.info["sfreq"]
    info = recordings._inspect_image(path, kind)
    if not info.get("sfreq") or info.get("n_times", 0) <= 0:
        raise ValueError(
            f"{path.name}: no timeseries axis — cannot place inference windows"
        )
    return float(info["duration_s"])


def _recording_sfreq(path: Path) -> float | None:
    """Sampling rate of a recording, or None when the format has none."""
    from universal_brain_engine.datasets import recordings

    try:
        info = recordings.inspect(str(path))
    except Exception:  # noqa: BLE001 — sfreq is advisory only
        return None
    sfreq = info.get("sfreq")
    return float(sfreq) if sfreq else None


def _sha256(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _ub_version() -> str | None:
    try:
        from importlib.metadata import version

        return version("universal-brain")
    except Exception:  # noqa: BLE001
        return None


def _engine_version() -> str | None:
    try:
        from importlib.metadata import version

        return version("universal-brain-engine")
    except Exception:  # noqa: BLE001
        return None


def _git_commit() -> str | None:
    import subprocess

    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
            cwd=Path(__file__).resolve().parents[3],
        )
        return out.stdout.strip() or None
    except Exception:  # noqa: BLE001
        return None


def _signal_info(path: Path) -> dict[str, Any]:
    """Best-effort channel/signal metadata for the manifest."""
    try:
        from universal_brain_engine.datasets.recordings import inspect

        info = inspect(str(path))
        return {
            "format": info.get("format"),
            "sfreq": info.get("sfreq"),
            "n_channels": info.get("n_channels"),
            "channel_names": info.get("channel_names"),
            "channel_types": info.get("channel_types"),
            "channel_units": info.get("channel_units"),
            "n_annotations": info.get("n_annotations"),
        }
    except Exception:  # noqa: BLE001 — provenance is best-effort
        return {"note": "recording inspect unavailable"}


def _provenance_manifest(
    *,
    path: Path,
    run_id: str,
    size: str,
    device: str,
    starts: list[float],
    duration: float,
    sfreq: float | None,
    modality_hint: str | None,
    modality_mismatch: bool,
    sfreq_warning: str | None,
    encoder_device: str,
    torch_version: str,
    artifacts: dict[str, Any],
    created_at: str,
) -> dict[str, Any]:
    """§5.1 structured provenance manifest (``manifest_version`` 1).

    Distinguishes reproducibility levels honestly: this manifest supports
    *configuration* and *scientific* reproducibility; bitwise identity is
    not promised across hardware/backends.
    """
    import platform

    return {
        "manifest_version": 1,
        "run_id": run_id,
        "created_at": created_at,
        "reproducibility": {
            "level": "configuration",
            "note": (
                "records everything needed to reconstruct the analysis; "
                "bitwise-identical outputs are not guaranteed across "
                "hardware or numerical backends"
            ),
        },
        "input": {
            "path": str(path),
            "sha256": _sha256(path),
            "format": path.suffix.lower().lstrip("."),
            "size_bytes": path.stat().st_size,
            "sfreq": sfreq,
            "modality_hint": modality_hint,
            "modality_mismatch": modality_mismatch,
            "sfreq_warning": sfreq_warning,
        },
        "model": {
            "size": size,
            "device": device,
            "universal_brain_version": _ub_version(),
            "checkpoint_revision": None,
            "checkpoint_note": (
                "checkpoint revision/hash is not exposed by the UB loader"
            ),
        },
        "preprocessing": {
            "processor": "universal-brain Processor",
            "starts_s": starts,
            "window_duration_s": duration,
            "n_windows": len(starts),
        },
        "signal": _signal_info(path),
        "windowing": {
            "mode": "explicit_starts",
            "window_duration_s": duration,
            "timing_mode": "sample_count",
            "gap_policy": None,
        },
        "events": {
            "policy": None,
            "note": (
                "file inference carries no live events; experiments align "
                "recording annotations to windows downstream"
            ),
        },
        "software": {
            "python": platform.python_version(),
            "torch": torch_version,
            "numpy": __import__("numpy").__version__,
            "engine": _engine_version(),
            "git_commit": _git_commit(),
        },
        "execution": {
            "compute_device": encoder_device,
            "dtype": "float32",
            "deterministic": False,
        },
        "artifacts": artifacts,
    }


def run_inference(
    recording_path: str,
    size: str,
    device: str,
    starts: list[float] | None = None,
    duration: float | None = None,
    max_windows: int = 32,
    progress_cb: Callable[[str, float, str | None], None] | None = None,
) -> dict[str, Any]:
    """Extract token embeddings for a recording.

    ``duration=None`` uses the modality's official window length
    (``MODALITIES[device]["window_s"]``) instead of a hardcoded value.

    Returns metadata + paths to .npy artefacts. Emits progress via progress_cb
    as (stage, fraction, detail).
    """
    if size not in SIZES:
        raise ValueError(f"unknown model size '{size}'")
    if device not in DEVICES:
        raise ValueError(f"unknown device '{device}' (expected one of {DEVICES})")
    if duration is None:
        duration = MODALITIES[device]["window_s"]

    path = Path(recording_path)
    if not path.is_file():
        raise FileNotFoundError(f"not a file: {recording_path}")

    # Best-effort modality hint from the file itself — recorded, not enforced.
    from universal_brain_engine.datasets.recordings import modality_of

    modality_hint = modality_of(path)
    modality_mismatch = bool(modality_hint and modality_hint != device)

    # §7.1: compare the recording's rate against the modality's official
    # expectation — advisory warning, never enforced (processors resample).
    expected_sfreq = MODALITIES[device].get("expected_sfreq")
    sfreq = _recording_sfreq(path)
    sfreq_warning = None
    if sfreq and expected_sfreq and abs(sfreq - expected_sfreq) / expected_sfreq > 0.15:
        sfreq_warning = (
            f"recording sfreq {sfreq:g} Hz differs >15% from the {device} "
            f"expectation {expected_sfreq:g} Hz"
        )

    # Default: evenly spaced windows across the recording, capped.
    if starts is None:
        total = _recording_duration_s(path)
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

    # §8: immutable, run-specific output directory — repeated inference on
    # the same recording never overwrites earlier artefacts.
    import time as _time
    import uuid as _uuid

    run_id = f"run_{_time.strftime('%Y%m%dT%H%M%S')}_{_uuid.uuid4().hex[:6]}"
    out_dir = path.parent / "embeddings" / run_id
    out_dir.mkdir(parents=True, exist_ok=False)
    stem = f"{path.stem}__{size}__{device}"
    tokens_path = out_dir / f"{stem}_tokens.npy"
    pooled_path = out_dir / f"{stem}_mean.npy"
    np.save(tokens_path, tokens_np.astype(np.float32))
    np.save(pooled_path, pooled.astype(np.float32))

    manifest = {
        name: {"path": str(p), "sha256": _sha256(p)}
        for name, p in (
            ("tokens", tokens_path),
            ("pooled", pooled_path),
        )
    }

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
                "modality_hint": modality_hint,
                "modality_mismatch": modality_mismatch,
                "sfreq": sfreq,
                "sfreq_warning": sfreq_warning,
                "created_at": _time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "universal_brain_version": _ub_version(),
                "tokens_path": str(tokens_path),
                "pooled_path": str(pooled_path),
                "manifest": manifest,
            },
            indent=2,
        )
    )

    # §5.1: structured, versioned provenance manifest. References the input
    # by checksum/path — large data is never duplicated into the manifest.
    manifest_doc = _provenance_manifest(
        path=path,
        run_id=run_id,
        size=size,
        device=device,
        starts=starts,
        duration=duration,
        sfreq=sfreq,
        modality_hint=modality_hint,
        modality_mismatch=modality_mismatch,
        sfreq_warning=sfreq_warning,
        encoder_device=str(encoder_device),
        torch_version=torch.__version__,
        artifacts=manifest,
        created_at=_time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    )
    (out_dir / "manifest.json").write_text(json.dumps(manifest_doc, indent=2))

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
        "modality_hint": modality_hint,
        "modality_mismatch": modality_mismatch,
        "sfreq": sfreq,
        "sfreq_warning": sfreq_warning,
        "run_id": run_id,
        "manifest_path": str(out_dir / "manifest.json"),
        "torch_version": torch.__version__,
        "tokens_path": str(tokens_path),
        "pooled_path": str(pooled_path),
        "meta_path": str(meta_path),
    }
