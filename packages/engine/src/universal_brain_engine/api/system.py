"""Core RPC methods exposed to the Tauri shell."""

import importlib.metadata
import platform
import sys

_TRACKED_PACKAGES = [
    "torch",
    "mne",
    "nibabel",
    "numpy",
    "scipy",
    "scikit-learn",
    "neuralset",
    "universal-brain",
]


def ping() -> dict:
    return {"pong": True}


def _accelerator() -> dict | None:
    """Torch compute devices — the only reliable GPU/MPS source we have."""
    try:
        import torch
    except ImportError:
        return None
    info: dict = {"torch": torch.__version__}
    try:
        info["cuda"] = bool(torch.cuda.is_available())
        if info["cuda"]:
            info["cuda_devices"] = [
                torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())
            ]
    except Exception:  # noqa: BLE001
        info["cuda"] = False
    mps = getattr(torch.backends, "mps", None)
    info["mps"] = bool(mps is not None and mps.is_available())
    return info


def health() -> dict:
    packages: dict[str, str | None] = {}
    for name in _TRACKED_PACKAGES:
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return {
        "python_version": platform.python_version(),
        "implementation": platform.python_implementation(),
        "executable": sys.executable,
        "packages": packages,
        "accelerator": _accelerator(),
    }
