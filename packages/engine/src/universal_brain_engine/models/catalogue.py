"""Universal Brain checkpoint catalogue.

Facts verified against the official model cards (Dec 2026 release, v0.1.x):
- sizes: xtiny, tiny, small, base; large has no released checkpoint
- devices/modalities: eeg, meg, ieeg, fnirs, fmri
- license: CC BY-NC 4.0 (non-commercial)
- weights auto-download from the HF Hub on first load_processor/load_encoder
"""

from __future__ import annotations

SIZES = {
    "xtiny": {"params_m": 1.6, "width": 128, "layers": 6, "token_dim": 128},
    "tiny": {"params_m": 5.3, "width": 192, "layers": 12, "token_dim": 192},
    "small": {"params_m": 21.0, "width": 384, "layers": 12, "token_dim": 384},
    "base": {"params_m": 85.0, "width": 768, "layers": 12, "token_dim": 768},
}

DEVICES = ["eeg", "meg", "ieeg", "fnirs", "fmri"]

# Per-modality inference contract (PROMPT.md §7.1). Window durations and
# rates are the official Universal Brain requirements — the processor
# resamples internally, these values only drive window placement.
MODALITIES = {
    "eeg": {
        "window_s": 8.0,
        "expected_sfreq": 200.0,
        "spatial": "channels",
        "units": "V (MNE canonical)",
        "preprocessing": "processor handles filtering/resampling",
        "input": "(windows, channels, time)",
        "formats": ["fif", "edf", "bdf", "vhdr", "set", "snirf"],
        "notes": " scalp EEG; channel positions in MNI305",
    },
    "meg": {
        "window_s": 8.0,
        "expected_sfreq": 200.0,
        "spatial": "channels",
        "units": "T (MNE canonical)",
        "preprocessing": "processor handles filtering/resampling",
        "input": "(windows, channels, time)",
        "formats": ["fif"],
        "notes": "MEG; gradiometer/magnetometer channels, MNI305 positions",
    },
    "ieeg": {
        "window_s": 8.0,
        "expected_sfreq": 500.0,
        "spatial": "channels",
        "units": "V (MNE canonical)",
        "preprocessing": "processor handles filtering/resampling",
        "input": "(windows, channels, time)",
        "formats": ["fif", "edf", "bdf", "vhdr", "set", "snirf"],
        "notes": "intracranial EEG; head-frame positions ×4.348",
    },
    "fnirs": {
        "window_s": 16.0,
        "expected_sfreq": 5.0,
        "spatial": "channels",
        "units": "molar concentration (SNIRF)",
        "preprocessing": "processor handles filtering/resampling",
        "input": "(windows, channels, time)",
        "formats": ["snirf", "fif"],
        "notes": "fNIRS; source–detector midpoint geometry",
    },
    "fmri": {
        "window_s": 16.0,
        "expected_sfreq": 1.0,
        "spatial": "volume",
        "units": "a.u. (NIfTI/CIFTI)",
        "preprocessing": "processor handles resampling; 5 s post-stimulus context",
        "input": "(windows, voxels/vertices, time)",
        "formats": ["nii", "nii.gz", "dtseries.nii", "dtseries.nii.gz"],
        "notes": "fMRI; 5 s post-stimulus context inside each window",
    },
}

# Rough HF repo sizes are not published; we report cache-measured size.


def catalogue() -> dict:
    models = []
    for size, meta in SIZES.items():
        models.append(
            {
                "id": size,
                "name": f"Universal Brain {size.capitalize()}",
                "family": "Universal Brain",
                "version": "0.1.1",
                "architecture": f"{meta['layers']}L × {meta['width']}w masked autoencoder",
                "parameters_m": meta["params_m"],
                "token_dim": meta["token_dim"],
                "modalities": DEVICES,
                "license": "CC BY-NC 4.0",
                "hf_repo": f"facebook/universal-brain-{size}",
                "docs_url": "https://github.com/facebookresearch/universal-brain",
                "available": True,
            }
        )
    models.append(
        {
            "id": "large",
            "name": "Universal Brain Large",
            "family": "Universal Brain",
            "version": None,
            "architecture": "24L × 1024w",
            "parameters_m": 308.0,
            "token_dim": 1024,
            "modalities": DEVICES,
            "license": "CC BY-NC 4.0",
            "hf_repo": None,
            "docs_url": "https://github.com/facebookresearch/universal-brain",
            "available": False,
            "unavailable_reason": "No official checkpoint released yet",
        }
    )
    return {
        "models": models,
        "devices": DEVICES,
        "modalities": MODALITIES,
        "license_note": "CC BY-NC 4.0 — non-commercial research use",
    }
