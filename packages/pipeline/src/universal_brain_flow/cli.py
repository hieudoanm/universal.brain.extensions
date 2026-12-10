"""ubflow — CLI for universal_brain_flow pipelines."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import yaml
from universal_brain_engine.analytics import embeddings as embeddings_api
from universal_brain_engine.datasets import fetch as fetch_api
from universal_brain_engine.datasets import preprocess as preprocess_api
from universal_brain_engine.experiments import runner as experiments_api

from .dataset import Dataset
from .pipeline import STAGES, Pipeline, compare, load_record


def _print(obj) -> None:
    print(json.dumps(obj, indent=2, default=str))


def _cmd_dataset(args) -> int:
    if args.command == "fetch":
        _print(fetch_api.fetch(args.name))
        return 0
    if args.command == "fetchers":
        _print({"fetchers": fetch_api.available()})
        return 0
    ds = Dataset.open(args.path)
    if args.command == "inspect":
        _print(ds.info)
    else:
        _print(ds.validation)
        return 0 if ds.valid else 1
    return 0


def _cmd_preprocess(args) -> int:
    _print(
        preprocess_api.run(
            args.path,
            args.out,
            lowpass=args.lowpass,
            highpass=args.highpass,
            resample=args.resample,
            tmin=args.tmin,
            tmax=args.tmax,
            interpolate_bads=args.interpolate_bads,
        )
    )
    return 0


def _cmd_analysis(args) -> int:
    fns = {
        "pca": lambda: embeddings_api.pca(args.path, n_components=args.components),
        "umap": lambda: embeddings_api.umap(
            args.path,
            n_components=args.components,
            n_neighbors=args.neighbors,
            min_dist=args.min_dist,
            random_state=args.seed,
        ),
        "tsne": lambda: embeddings_api.tsne(
            args.path,
            n_components=args.components,
            perplexity=args.perplexity,
            random_state=args.seed,
        ),
        "cluster": lambda: embeddings_api.cluster(
            args.path, n_clusters=args.clusters, random_state=args.seed
        ),
    }
    result = fns[args.command]()
    out = Path(args.out) if args.out else None
    if out:
        out.mkdir(parents=True, exist_ok=True)
        coords = result.pop("coords", None)
        if coords is not None:
            import numpy as np

            np.save(
                out / f"{args.command}_coords.npy", np.asarray(coords, dtype=np.float32)
            )
            result["coords_path"] = str(out / f"{args.command}_coords.npy")
        (out / f"{args.command}_result.json").write_text(
            json.dumps(result, indent=2, default=str)
        )
    _print(result if not out else {k: v for k, v in result.items() if k != "coords"})
    return 0


def _cmd_experiment(args) -> int:
    if args.command == "run":
        rec = experiments_api.run_experiment(
            project_root=args.project_root,
            embedding_path=args.embedding,
            model=args.model,
            split=args.split,
            test_size=args.test_size,
            seed=args.seed,
            label_source=args.label_source,
            labels=args.labels,
            include_codes=(
                args.include_codes.split(",") if args.include_codes else None
            ),
            event_policy=args.event_policy,
            groups=args.groups.split(",") if args.groups else None,
            cv_folds=args.cv_folds,
            embargo_windows=args.embargo_windows,
            validation=args.validation,
        )
        _print(rec)
        return 0
    if args.command == "list":
        _print(experiments_api.list_experiments(args.project_root))
        return 0
    if args.command == "compare":
        _print(compare(args.a, args.b))
        return 0
    # show
    _print(load_record(args.dir))
    return 0


def _cmd_export(args) -> int:
    src = Path(args.from_dir)
    dst = Path(args.to)
    dst.mkdir(parents=True, exist_ok=True)
    copied = []
    for f in src.rglob("*"):
        if f.is_file() and f.suffix in {".json", ".npy", ".csv", ".md"}:
            rel = f.relative_to(src)
            target = dst / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, target)
            copied.append(str(rel))
    _print({"exported": len(copied), "to": str(dst), "files": copied})
    return 0


def _cmd_pipeline(args) -> int:
    if args.config:
        cfg = yaml.safe_load(Path(args.config).read_text())
        stages = cfg.get("stages", [])
        out_dir = cfg.get("out_dir") or args.out
        path = cfg.get("dataset") or args.dataset
    else:
        stages = [
            {
                "name": n.strip(),
                "params": _pipeline_params(args) if n.strip() != "validate" else {},
            }
            for n in args.stages.split(",")
        ]
        out_dir, path = args.out, args.dataset
    if not path:
        print("dataset path required (--dataset or config 'dataset')", file=sys.stderr)
        return 2
    record = Pipeline(stages).run(path, out_dir or "./ubflow_out")
    _print({k: record[k] for k in ("id", "status", "duration_s", "out_dir")})
    return 0 if record["status"] == "completed" else 1


def _pipeline_params(args) -> dict:
    p = {}
    if args.model_size:
        p["model_size"] = args.model_size
    if args.device:
        p["device"] = args.device
    if args.duration:
        p["duration"] = args.duration
    if args.max_windows:
        p["max_windows"] = args.max_windows
    if args.components:
        p["components"] = args.components
    if args.neighbors:
        p["n_neighbors"] = args.neighbors
    if args.min_dist is not None:
        p["min_dist"] = args.min_dist
    if args.clusters:
        p["n_clusters"] = args.clusters
    if args.perplexity is not None:
        p["perplexity"] = args.perplexity
    if args.window_s is not None:
        p["window_s"] = args.window_s
    if args.model:
        p["model"] = args.model
    if args.split != "block":
        p["split"] = args.split
    if args.seed is not None:
        p["seed"] = args.seed
    return p


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="ubflow", description="universal-brain-flow pipeline CLI"
    )
    sub = ap.add_subparsers(dest="group", required=True)

    ds = sub.add_parser("dataset", help="inspect or validate a recording")
    ds_sub = ds.add_subparsers(dest="command", required=True)
    for cmd in ("inspect", "validate"):
        p = ds_sub.add_parser(cmd)
        p.add_argument("path")
        p.set_defaults(func=_cmd_dataset)
    p = ds_sub.add_parser("fetch", help="download a public dataset")
    p.add_argument("name", help="see 'dataset fetchers'")
    p.set_defaults(func=_cmd_dataset)
    p = ds_sub.add_parser("fetchers", help="list fetchable datasets")
    p.set_defaults(func=_cmd_dataset)

    pp = sub.add_parser("preprocess", help="filter/resample/crop a recording")
    pp.add_argument("path")
    pp.add_argument("out", help="output .fif path")
    pp.add_argument("--lowpass", type=float)
    pp.add_argument("--highpass", type=float)
    pp.add_argument("--resample", type=float)
    pp.add_argument("--tmin", type=float)
    pp.add_argument("--tmax", type=float)
    pp.add_argument("--interpolate-bads", action="store_true")
    pp.set_defaults(func=_cmd_preprocess)

    an = sub.add_parser("analysis", help="run analysis on an embedding .npy")
    an_sub = an.add_subparsers(dest="command", required=True)
    for cmd in ("pca", "umap", "tsne", "cluster"):
        p = an_sub.add_parser(cmd)
        p.add_argument("path", help="embedding .npy (pooled or tokens)")
        p.add_argument("--components", type=int, default=3)
        p.add_argument("--neighbors", type=int, default=15)
        p.add_argument("--min-dist", type=float, default=0.1)
        p.add_argument("--perplexity", type=float, default=30.0)
        p.add_argument("--clusters", type=int, default=4)
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--out", help="optional output dir for coords/results")
        p.set_defaults(func=_cmd_analysis)

    ex = sub.add_parser("experiment", help="run/list/compare experiments")
    ex_sub = ex.add_subparsers(dest="command", required=True)
    p = ex_sub.add_parser("run")
    p.add_argument("--project-root", required=True)
    p.add_argument("--embedding", required=True)
    p.add_argument("--model", default="logistic_regression")
    p.add_argument("--split", default="block", choices=["block", "group", "random"])
    p.add_argument("--test-size", type=float, default=0.25)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--label-source",
        default="events",
        choices=["events", "synthetic"],
        help="events = recording annotations; synthetic = per-window ids "
        "(smoke test only, results flagged synthetic)",
    )
    p.add_argument(
        "--labels",
        help="explicit labels: path to .npy/.txt file or inline use via SDK",
    )
    p.add_argument("--include-codes", help="comma-separated event codes")
    p.add_argument(
        "--event-policy",
        default="majority_overlap",
        choices=["majority_overlap", "onset", "overlap", "nearest"],
    )
    p.add_argument("--groups", help="comma-separated group ids")
    p.add_argument("--cv-folds", type=int, default=0)
    p.add_argument("--embargo-windows", type=int, default=0)
    p.add_argument(
        "--validation",
        choices=["random", "stratified", "group", "group_kfold", "temporal"],
        help="explicit validation strategy; fails clearly if unsatisfiable",
    )
    p.set_defaults(func=_cmd_experiment)
    p = ex_sub.add_parser("list")
    p.add_argument("project_root")
    p.set_defaults(func=_cmd_experiment)
    p = ex_sub.add_parser("show")
    p.add_argument("dir", help="pipeline out_dir containing experiment.json")
    p.set_defaults(func=_cmd_experiment)
    p = ex_sub.add_parser("compare")
    p.add_argument("a")
    p.add_argument("b")
    p.set_defaults(func=_cmd_experiment)

    xp = sub.add_parser("export", help="copy experiment artifacts to a dir")
    xp.add_argument("--from", dest="from_dir", required=True)
    xp.add_argument("--to", required=True)
    xp.set_defaults(func=_cmd_export)

    pl = sub.add_parser("pipeline", help="run a stage pipeline")
    pl.add_argument("--config", help="YAML config with 'stages' list")
    pl.add_argument("--dataset", help="recording path (or config 'dataset')")
    pl.add_argument(
        "--stages",
        default="validate",
        help=f"comma-separated stages: {', '.join(STAGES)}",
    )
    pl.add_argument("--out", help="output dir (default ./ubflow_out)")
    pl.add_argument("--model-size", default=None)
    pl.add_argument("--device", default=None)
    pl.add_argument("--duration", type=float, default=None)
    pl.add_argument("--max-windows", type=int, default=None)
    pl.add_argument("--components", type=int, default=None)
    pl.add_argument("--neighbors", type=int, default=None)
    pl.add_argument("--min-dist", type=float, default=None)
    pl.add_argument("--clusters", type=int, default=None)
    pl.add_argument("--perplexity", type=float, default=None)
    pl.add_argument("--window-s", type=float, default=None)
    pl.add_argument("--model", default=None)
    pl.add_argument("--split", default="block")
    pl.add_argument("--seed", type=int, default=None)
    pl.set_defaults(func=_cmd_pipeline)

    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
