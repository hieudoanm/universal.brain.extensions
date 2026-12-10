"""NeuralBench integration.

Wraps ``neuralbench.run_benchmark`` — benchmark versions, task/model
registries and evaluation logic all come from the official package; nothing
is reimplemented. Results are persisted as JSON under
``<project>/benchmarks/``.

Hardware honesty: foundation-model and full-suite evaluations require CUDA
per the official docs. We expose ``debug`` mode (CPU-friendly) and refuse
non-debug runs without CUDA rather than failing opaquely.
"""

from __future__ import annotations

import json
import time
import uuid
from pathlib import Path
from typing import Any

# Devices the Universal Brain family supports (NeuralBench also covers ecg/emg).
UB_DEVICES = ["eeg", "meg", "ieeg", "fmri", "fnirs"]


def _registry():
    from neuralbench import registry as reg

    return reg


def info() -> dict[str, Any]:
    reg = _registry()
    import torch

    devices = [d for d in reg.ALL_DEVICES if d in UB_DEVICES]
    tasks = sorted(reg.ALL_TASKS)
    models = sorted(reg.ALL_MODELS)
    # UB foundation models present in the registry (aliases may differ).
    fm_models = [
        m for m in models if "universal" in m or m in {"bbl", "biot", "brainbert"}
    ]
    return {
        "devices": devices,
        "all_devices": sorted(reg.ALL_DEVICES),
        "tasks": tasks,
        "models": models,
        "suites": sorted(reg.ALL_SUITES),
        "benchmark_versions": dict(reg.BENCHMARK_VERSIONS),
        "fm_models": fm_models,
        "hardware": {
            "cuda_available": torch.cuda.is_available(),
            "cuda_device_count": torch.cuda.device_count(),
            "cuda_names": [
                torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())
            ],
        },
        "note": (
            "Foundation-model and full-suite benchmarks require CUDA. "
            "Debug mode runs a small CPU-compatible subset for pipeline checks."
        ),
    }


def run(
    project_root: str,
    device: str,
    tasks: list[str],
    models: list[str] | None = None,
    datasets: list[str] | None = None,
    debug: bool = True,
    download: bool = False,
) -> dict[str, Any]:
    import torch
    from neuralbench import run_benchmark

    if device not in UB_DEVICES:
        raise ValueError(f"device must be one of {UB_DEVICES}")
    if not debug and not torch.cuda.is_available():
        raise RuntimeError(
            "Non-debug NeuralBench runs require CUDA; this machine has none. "
            "Use debug mode for CPU pipeline checks."
        )
    if not tasks:
        raise ValueError("at least one task required")

    results = run_benchmark(
        device=device,
        task=tasks,
        model=models,
        dataset=datasets,
        debug=debug,
        download=download,
    )

    record = {
        "id": uuid.uuid4().hex[:12],
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "kind": "neuralbench",
        "device": device,
        "tasks": tasks,
        "models": models,
        "datasets": datasets,
        "debug": debug,
        "download": download,
        "n_results": len(results),
        "results": results,
    }
    out_dir = Path(project_root) / "benchmarks"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"nb_{record['id']}.json"
    out_path.write_text(json.dumps(record, indent=2, default=str))
    record["record_path"] = str(out_path)
    return record


def list_runs(project_root: str) -> list[dict[str, Any]]:
    out_dir = Path(project_root) / "benchmarks"
    if not out_dir.is_dir():
        return []
    out = []
    for f in sorted(out_dir.glob("nb_*.json"), reverse=True):
        try:
            rec = json.loads(f.read_text())
            rec["record_path"] = str(f)
            out.append(rec)
        except json.JSONDecodeError:
            continue
    return out
