"""Pipeline orchestration: ordered stages over a Dataset.

A ``Pipeline`` is a list of stage dicts (``name`` + params). Supported
stages map onto engine functions — the SDK adds no new algorithms:

- ``validate``   — recordings.validate; fails the run if invalid
- ``preprocess`` — datasets.preprocess: filter/resample/crop → new .fif
- ``embed``      — models.inference.run_inference (Universal Brain tokens)
- ``pca``        — analytics.embeddings.pca on the pooled embedding
- ``umap``       — analytics.embeddings.umap on the pooled embedding
- ``cluster``    — analytics.embeddings.cluster (KMeans) on the embedding
- ``experiment`` — experiments.runner.run_experiment on the pooled embedding

``run`` writes an experiment record (JSON) with dataset checksum, stage
params, outputs, and software versions into ``out_dir``. Use
``load_record`` to reload it and ``compare`` to diff two runs.
"""

from __future__ import annotations

import json
import platform
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

from universal_brain_engine import __version__ as engine_version
from universal_brain_engine.analytics import embeddings as embeddings_api
from universal_brain_engine.analytics import features as features_api
from universal_brain_engine.datasets import preprocess as preprocess_api
from universal_brain_engine.datasets import recordings
from universal_brain_engine.experiments import runner as experiments_api
from universal_brain_engine.models import inference as inference_api

from .dataset import Dataset

STAGES = (
    "validate",
    "preprocess",
    "features",
    "embed",
    "pca",
    "umap",
    "tsne",
    "cluster",
    "experiment",
)

# Custom stage registry — Phase 7 extensibility. A stage callable receives
# the run context dict and returns a JSON-serialisable result dict; it may
# mutate ctx (e.g. set ctx["data_path"] or ctx["pooled_path"]).
CUSTOM_STAGES: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {}


def register_stage(name: str, fn: Callable[[dict[str, Any]], dict[str, Any]]) -> None:
    """Register a custom pipeline stage usable by name in ``Pipeline``."""
    CUSTOM_STAGES[name] = fn


def _versions() -> dict[str, str]:
    v: dict[str, str] = {
        "python": platform.python_version(),
        "universal-brain-flow": __import__("universal_brain_flow").__version__,
        "universal-brain-engine": engine_version,
    }
    try:
        import torch

        v["torch"] = torch.__version__
    except ImportError:
        pass
    return v


def _run_stage(
    name: str, params: dict[str, Any], ctx: dict[str, Any]
) -> dict[str, Any]:
    custom = CUSTOM_STAGES.get(name)
    if custom is not None:
        # Pass the live ctx (not a copy) so documented mutations of
        # ctx["data_path"]/ctx["pooled_path"] actually propagate; "params"
        # is injected for the call and removed afterwards.
        ctx["params"] = params
        try:
            return custom(ctx)
        finally:
            ctx.pop("params", None)

    if name == "validate":
        report = recordings.validate(ctx["dataset"].path)
        if not report["valid"]:
            raise RuntimeError(f"dataset invalid: {report['errors']}")
        return {"validation": report}

    if name == "preprocess":
        out_path = Path(ctx["out_dir"]) / params.get("out_name", "preprocessed.fif")
        result = preprocess_api.run(
            ctx["data_path"],
            str(out_path),
            lowpass=params.get("lowpass"),
            highpass=params.get("highpass"),
            resample=params.get("resample"),
            tmin=params.get("tmin"),
            tmax=params.get("tmax"),
            interpolate_bads=bool(params.get("interpolate_bads", False)),
        )
        ctx["data_path"] = result["output"]
        return result

    if name == "features":
        result = features_api.bandpower(
            ctx["data_path"],
            str(ctx["out_dir"]),
            window_s=params.get("window_s", 4.0),
            max_windows=params.get("max_windows"),
        )
        ctx["pooled_path"] = result["npy_path"]
        return result

    if name == "embed":
        return {
            "embedding": inference_api.run_inference(
                ctx["data_path"],
                size=params.get("model_size", "tiny"),
                device=params.get("device", "eeg"),
                duration=params.get("duration"),
                max_windows=params.get("max_windows", 32),
            )
        }

    if name in ("pca", "umap", "tsne"):
        pooled = params.get("embedding") or ctx.get("pooled_path")
        if not pooled:
            raise ValueError(
                f"{name} stage needs 'embedding' path or a prior embed/features stage"
            )
        fns = {
            "pca": embeddings_api.pca,
            "umap": embeddings_api.umap,
            "tsne": embeddings_api.tsne,
        }
        kwargs_map = {
            "pca": {"n_components": params.get("components", 3)},
            "umap": {
                "n_components": params.get("components", 2),
                "n_neighbors": params.get("n_neighbors", 15),
                "min_dist": params.get("min_dist", 0.1),
                "random_state": params.get("seed", 0),
            },
            "tsne": {
                "n_components": params.get("components", 2),
                "perplexity": params.get("perplexity", 30.0),
                "random_state": params.get("seed", 0),
            },
        }
        result = fns[name](str(pooled), **kwargs_map[name])
        coords = Path(ctx["out_dir"]) / f"{name}_coords.npy"
        import numpy as np

        np.save(coords, np.asarray(result.pop("coords"), dtype=np.float32))
        result["coords_path"] = str(coords)
        return result

    if name == "cluster":
        pooled = params.get("embedding") or ctx.get("pooled_path")
        if not pooled:
            raise ValueError(
                "cluster stage needs 'embedding' path or a prior embed stage"
            )
        return embeddings_api.cluster(
            str(pooled),
            n_clusters=params.get("n_clusters", 4),
            random_state=params.get("seed", 0),
        )

    if name == "experiment":
        pooled = params.get("embedding") or ctx.get("pooled_path")
        if not pooled:
            raise ValueError(
                "experiment stage needs 'embedding' path or a prior embed stage"
            )
        return experiments_api.run_experiment(
            project_root=str(ctx["out_dir"]),
            embedding_path=str(pooled),
            model=params.get("model", "logistic_regression"),
            split=params.get("split", "block"),
            test_size=params.get("test_size", 0.25),
            seed=params.get("seed", 0),
            labels=params.get("labels"),
            label_source=params.get("label_source", "events"),
            include_codes=params.get("include_codes"),
            event_policy=params.get("event_policy", "majority_overlap"),
            groups=params.get("groups"),
            cv_folds=params.get("cv_folds", 0),
            embargo_windows=params.get("embargo_windows", 0),
            validation=params.get("validation"),
        )

    raise ValueError(
        f"unknown stage '{name}' (built-in: {', '.join(STAGES)}; "
        f"custom: {', '.join(CUSTOM_STAGES) or 'none'})"
    )


class Pipeline:
    def __init__(self, stages: list[dict[str, Any]]):
        for s in stages:
            name = s.get("name")
            if name not in STAGES and name not in CUSTOM_STAGES:
                raise ValueError(f"unknown stage '{name}'")
        self.stages = stages

    def run(
        self,
        dataset_path: str | Path,
        out_dir: str | Path,
        *,
        checksum_file: bool = True,
    ) -> dict[str, Any]:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        ds = Dataset.open(dataset_path, checksum_file=checksum_file)

        ctx: dict[str, Any] = {
            "dataset": ds,
            "data_path": ds.path,
            "out_dir": out,
            "pooled_path": None,
        }
        stage_results: list[dict[str, Any]] = []
        t0 = time.time()
        try:
            for spec in self.stages:
                name, params = spec["name"], spec.get("params", {})
                st = time.time()
                result = _run_stage(name, params, ctx)
                stage_duration = round(time.time() - st, 3)
                if name == "embed" and isinstance(result, dict):
                    emb = result.get("embedding", result)
                    ctx["pooled_path"] = emb.get("pooled_path") or emb.get("mean_path")
                    stage_results.append(
                        {
                            "name": name,
                            "params": params,
                            "duration_s": stage_duration,
                            "outputs": {
                                k: v
                                for k, v in emb.items()
                                if k.endswith("_path")
                                or k in ("shape", "dtype", "device")
                            },
                        }
                    )
                else:
                    stage_results.append(
                        {
                            "name": name,
                            "params": params,
                            "duration_s": stage_duration,
                            "result": result,
                        }
                    )
        except Exception as exc:
            record = self._record(ds, stage_results, out, t0, "failed", str(exc))
            (out / "experiment.json").write_text(json.dumps(record, indent=2))
            raise

        record = self._record(ds, stage_results, out, t0, "completed", None)
        record["artifacts"] = _artifact_manifest(out)
        (out / "experiment.json").write_text(json.dumps(record, indent=2))
        return record

    def to_dict(self) -> dict[str, Any]:
        """Serialise the pipeline configuration (§9.3)."""
        return {"stages": self.stages}

    @classmethod
    def from_dict(cls, cfg: dict[str, Any]) -> Pipeline:
        """Build a Pipeline from a ``to_dict``/YAML config mapping."""
        return cls(cfg["stages"])

    @staticmethod
    def _record(
        ds: Dataset,
        stages: list[dict],
        out: Path,
        t0: float,
        status: str,
        error: str | None,
    ) -> dict[str, Any]:
        return {
            "id": f"exp_{uuid.uuid4().hex[:12]}",
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "status": status,
            "error": error,
            "duration_s": round(time.time() - t0, 3),
            "dataset": {
                "path": ds.path,
                "name": ds.name,
                "sha256": ds.info.get("sha256"),
                "format": ds.info.get("format"),
                "kind": ds.info.get("kind"),
                "sfreq": ds.info.get("sfreq"),
                "n_channels": ds.info.get("n_channels"),
                "duration_s": ds.info.get("duration_s"),
            },
            "stages": stages,
            "out_dir": str(out),
            "versions": _versions(),
        }


def _sha256(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _artifact_manifest(out_dir: Path) -> list[dict[str, Any]]:
    """Checksum every artefact in the run dir (experiment.json excluded —
    it is written after this manifest is computed)."""
    manifest = []
    for p in sorted(out_dir.rglob("*")):
        if p.is_file() and p.name != "experiment.json":
            manifest.append(
                {
                    "path": str(p.relative_to(out_dir)),
                    "sha256": _sha256(p),
                    "size_bytes": p.stat().st_size,
                }
            )
    return manifest


def load_record(out_dir: str | Path) -> dict[str, Any]:
    """Reload an experiment record written by ``Pipeline.run``."""
    path = Path(out_dir) / "experiment.json"
    if not path.exists():
        raise FileNotFoundError(f"no experiment record at {path}")
    return json.loads(path.read_text())


def compare(dir_a: str | Path, dir_b: str | Path) -> dict[str, Any]:
    """Diff the metrics of the ``experiment`` stages in two run records.

    Returns ``{metrics: {name: {a, b, delta}}, stages_a, stages_b}``.
    """
    a, b = load_record(dir_a), load_record(dir_b)

    def metrics(rec: dict[str, Any]) -> dict[str, float]:
        for s in rec.get("stages", []):
            if s.get("name") == "experiment":
                res = s.get("result") or {}
                m = res.get("metrics") or {}
                return {
                    k: float(v) for k, v in m.items() if isinstance(v, (int, float))
                }
        return {}

    ma, mb = metrics(a), metrics(b)
    names = sorted(set(ma) | set(mb))
    return {
        "a": {"id": a.get("id"), "out_dir": a.get("out_dir")},
        "b": {"id": b.get("id"), "out_dir": b.get("out_dir")},
        "metrics": {
            k: {
                "a": ma.get(k),
                "b": mb.get(k),
                "delta": (mb[k] - ma[k]) if k in ma and k in mb else None,
            }
            for k in names
        },
    }
