"""Downstream decoding experiments on saved embeddings.

Leakage rules enforced here:
- ``block`` split: first part of the window sequence trains, tail tests —
  no temporal overlap.
- ``group`` split: windows sharing a group id never cross partitions.
- ``random`` split warns when groups exist (same-group leakage risk).
Test data never influences fitting or preprocessing: the scaler is fit on
train only (inside the sklearn Pipeline).
"""

from __future__ import annotations

import json
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np

_MODELS = {
    "logistic_regression": "sklearn.linear_model.LogisticRegression",
    "linear_regression": "sklearn.linear_model.LinearRegression",
    "svc": "sklearn.svm.SVC",
    "random_forest": "sklearn.ensemble.RandomForestClassifier",
}


def _load_pooled(path: str) -> np.ndarray:
    arr = np.load(path)
    if arr.ndim == 3:
        arr = arr.mean(axis=1)
    return np.asarray(arr, dtype=np.float64)


def _meta_for(pooled_path: Path) -> dict[str, Any]:
    meta_name = pooled_path.name.replace("_mean.npy", "_meta.json")
    if meta_name == pooled_path.name:
        return {}  # not a UB pooled artefact — no sidecar expected
    meta = pooled_path.with_name(meta_name)
    if meta.exists():
        return json.loads(meta.read_text())
    return {}


def _event_labels(
    recording: str,
    starts: list[float],
    duration: float,
    include_codes: set[str] | None = None,
) -> list[str | None]:
    """Assign each window the most frequent annotation/event label inside it."""
    import mne

    from universal_brain_engine.datasets.recordings import _reader_for

    raw = _reader_for(Path(recording))(recording, preload=False)
    # Prefer stimulus-channel events; fall back to annotations.
    try:
        stim_picks = mne.pick_types(raw.info, stim=True)
        stim_names = [raw.ch_names[i] for i in stim_picks]
        if not stim_names:
            raise ValueError("no stim channels")
        events = mne.find_events(raw, stim_channel=stim_names, verbose="error")
        times = events[:, 0] / raw.info["sfreq"]
        # events[:,2] is the trigger code, not a channel index.
        names = [str(int(code)) for code in events[:, 2]]
        if include_codes is not None:
            keep_ev = np.array([n in include_codes for n in names])
            times = times[keep_ev]
            names = [n for n, k in zip(names, keep_ev) if k]
    except Exception:  # noqa: BLE001 — no stim channel/annotations is normal
        events = None
        names = []
        times = np.array([])
    if events is None or len(times) == 0:
        if raw.annotations and len(raw.annotations.onset):
            times = raw.annotations.onset
            names = list(raw.annotations.description)
        else:
            return [None] * len(starts)

    labels: list[str | None] = []
    for s in starts:
        mask = (times >= s) & (times < s + duration)
        if not mask.any():
            labels.append(None)
            continue
        vals, counts = np.unique(np.asarray(names)[mask], return_counts=True)
        labels.append(str(vals[int(np.argmax(counts))]))
    return labels


def _make_model(kind: str, seed: int):
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    if kind == "logistic_regression":
        from sklearn.linear_model import LogisticRegression

        est = LogisticRegression(max_iter=1000, random_state=seed)
    elif kind == "linear_regression":
        from sklearn.linear_model import LinearRegression

        est = LinearRegression()
    elif kind == "svc":
        from sklearn.svm import SVC

        est = SVC(kernel="rbf", random_state=seed)
    elif kind == "random_forest":
        from sklearn.ensemble import RandomForestClassifier

        est = RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=-1)
    else:
        raise ValueError(f"unknown model '{kind}'")
    return make_pipeline(StandardScaler(), est)


def _metrics(y_true: np.ndarray, y_pred: np.ndarray, is_clf: bool) -> dict[str, float]:
    if is_clf:
        from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

        return {
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
            "f1_macro": float(
                f1_score(y_true, y_pred, average="macro", zero_division=0)
            ),
        }
    from sklearn.metrics import mean_absolute_error, r2_score

    return {
        "r2": float(r2_score(y_true, y_pred)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(np.mean((y_true - y_pred) ** 2))),
    }


def _split(
    n: int,
    strategy: str,
    test_size: float,
    seed: int,
    y: np.ndarray,
    is_clf: bool,
    groups: np.ndarray | None,
    embargo: int = 0,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    warnings_: list[str] = []
    rng = np.random.default_rng(seed)

    if strategy == "block":
        cut = int(n * (1 - test_size))
        train_end = max(0, cut - embargo)
        train = np.arange(train_end)
        test = np.arange(cut, n)
        if embargo:
            warnings_.append(
                f"embargo: {embargo} window(s) dropped between train and test"
            )
        warnings_.append("temporal split: test windows are strictly later than train")
    elif strategy == "group":
        if groups is None or len(set(groups)) < 2:
            raise ValueError("group split needs ≥2 distinct group ids")
        uniq = np.unique(groups)
        rng.shuffle(uniq)
        n_test_groups = max(1, round(len(uniq) * test_size))
        test_groups = set(uniq[:n_test_groups])
        test = np.array([i for i, g in enumerate(groups) if g in test_groups])
        train = np.array([i for i, g in enumerate(groups) if g not in test_groups])
        warnings_.append(f"group split: {len(test_groups)}/{len(uniq)} groups held out")
    else:  # random
        from sklearn.model_selection import train_test_split

        tr, te = train_test_split(
            np.arange(n),
            test_size=test_size,
            random_state=seed,
            stratify=y if is_clf else None,
        )
        train, test = np.sort(tr), np.sort(te)
        if groups is not None and len(set(groups)) > 1:
            warnings_.append(
                "random split may place same-group samples in train and test"
            )
    return train, test, warnings_


def run_experiment(
    project_root: str,
    embedding_path: str,
    model: str = "logistic_regression",
    split: str = "block",
    test_size: float = 0.25,
    seed: int = 0,
    labels: list[str] | None = None,
    label_source: str = "events",
    include_codes: set[str] | None = None,
    groups: list[str] | None = None,
    cv_folds: int = 0,
    embargo_windows: int = 0,
    cancel_cb: Any = None,
) -> dict[str, Any]:
    if cancel_cb:
        cancel_cb()
    pooled = Path(embedding_path)
    X = _load_pooled(str(pooled))
    meta = _meta_for(pooled)
    starts = meta.get("starts", [float(i) for i in range(X.shape[0])])
    duration = meta.get("duration", 8.0)
    recording = meta.get("recording")

    if labels is None:
        if label_source == "events" and recording:
            raw_labels = _event_labels(
                recording, starts, duration, include_codes=include_codes
            )
        elif label_source == "index":
            raw_labels = [f"w{i}" for i in range(X.shape[0])]
        else:
            raise ValueError("labels required (or use label_source='events'/'index')")
    else:
        raw_labels = labels

    if len(raw_labels) != X.shape[0]:
        raise ValueError(
            f"label count {len(raw_labels)} != embedding windows {X.shape[0]}"
        )

    # Drop unlabelled windows (e.g. rest periods) — alignment preserved.
    keep = [i for i, l in enumerate(raw_labels) if l is not None]
    dropped = X.shape[0] - len(keep)
    X = X[keep]
    y_raw = [raw_labels[i] for i in keep]

    uniq = sorted(set(y_raw))
    is_clf = len(uniq) <= 50 and all(isinstance(v, str) for v in y_raw)
    y = np.array(y_raw)
    if is_clf and len(uniq) < 2:
        raise ValueError("need ≥2 distinct labels for classification")
    y_num = y.astype(float) if not is_clf else y

    grp = np.array(groups)[keep] if groups and len(groups) == len(raw_labels) else None
    if grp is None:
        grp = np.array(["recording"] * len(y_raw))

    train, test, split_warnings = _split(
        len(y_num), split, test_size, seed, y_num, is_clf, grp, embargo_windows
    )

    model_obj = _make_model(model, seed)
    model_obj.fit(X[train], y_num[train])
    y_pred = model_obj.predict(X[test])
    metrics = _metrics(y_num[test], y_pred, is_clf)

    # Optional CV on the full labelled set (same splitter family).
    cv_result = None
    if cancel_cb:
        cancel_cb()
    if cv_folds and cv_folds > 1:
        from sklearn.model_selection import (
            GroupKFold,
            KFold,
            StratifiedGroupKFold,
            StratifiedKFold,
            cross_val_score,
        )

        n_groups = len(set(grp.tolist()))
        if n_groups > 1 and n_groups >= cv_folds:
            cv = (
                StratifiedGroupKFold(n_splits=cv_folds)
                if is_clf
                else GroupKFold(n_splits=cv_folds)
            )
            cv_groups = grp
            cv_kind = "group"
        else:
            if n_groups > 1:
                split_warnings.append(
                    f"CV fell back to non-grouped folds: {n_groups} groups < {cv_folds} folds"
                )
            cv = (
                StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=seed)
                if is_clf
                else KFold(n_splits=cv_folds, shuffle=True, random_state=seed)
            )
            cv_groups = None
            cv_kind = "kfold"
        cv_model = _make_model(model, seed)
        if cancel_cb:
            cancel_cb()
        scores = cross_val_score(
            cv_model,
            X,
            y_num,
            cv=cv,
            groups=cv_groups,
            scoring="accuracy" if is_clf else "r2",
        )
        cv_result = {
            "folds": cv_folds,
            "kind": cv_kind,
            "scores": scores.tolist(),
            "mean": float(scores.mean()),
        }

    warnings_ = list(split_warnings)
    if embargo_windows and split != "block":
        warnings_.append("embargo_windows only applies to split='block'")
    if dropped:
        warnings_.append(f"{dropped} windows dropped (no label)")
    if split == "random" and len(set(grp)) <= 1:
        warnings_.append(
            "all windows share one group — random split is the only option here"
        )

    record = {
        "id": uuid.uuid4().hex[:12],
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "project_root": project_root,
        "embedding_path": str(pooled),
        "recording": recording,
        "label_source": label_source,
        "n_windows": len(y_num),
        "n_dropped": int(dropped),
        "n_labels": len(uniq),
        "label_names": uniq[:50],
        "is_classification": bool(is_clf),
        "model": model,
        "split": split,
        "test_size": test_size,
        "seed": seed,
        "embargo_windows": int(embargo_windows),
        "train_size": len(train),
        "test_size_actual": len(test),
        "metrics": metrics,
        "cv": cv_result,
        "warnings": warnings_,
        "versions": {
            "sklearn": __import__("sklearn").__version__,
            "numpy": np.__version__,
        },
    }

    out_dir = Path(project_root) / "experiments"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"exp_{record['id']}.json"
    out_path.write_text(json.dumps(record, indent=2))
    record["record_path"] = str(out_path)
    return record


def list_experiments(project_root: str) -> list[dict[str, Any]]:
    out_dir = Path(project_root) / "experiments"
    if not out_dir.is_dir():
        return []
    out = []
    for f in sorted(out_dir.glob("exp_*.json"), reverse=True):
        try:
            rec = json.loads(f.read_text())
            rec["record_path"] = str(f)
            out.append(rec)
        except json.JSONDecodeError:
            continue
    return out


def compare(project_root: str, a: str, b: str) -> dict[str, Any]:
    """Diff metrics of two saved experiment records (by id or file path)."""
    out_dir = Path(project_root) / "experiments"

    def _load(ref: str) -> dict[str, Any]:
        p = Path(ref)
        if p.suffix != ".json":
            p = out_dir / f"exp_{ref}.json"
        if not p.exists():
            raise FileNotFoundError(f"experiment record not found: {ref}")
        return json.loads(p.read_text())

    ra, rb = _load(a), _load(b)
    ma, mb = ra.get("metrics", {}), rb.get("metrics", {})
    keys = sorted(set(ma) | set(mb))
    return {
        "a": {
            "id": ra.get("id"),
            "model": ra.get("model"),
            "split": ra.get("split"),
            "created_at": ra.get("created_at"),
        },
        "b": {
            "id": rb.get("id"),
            "model": rb.get("model"),
            "split": rb.get("split"),
            "created_at": rb.get("created_at"),
        },
        "metrics": {
            k: {
                "a": ma.get(k),
                "b": mb.get(k),
                "delta": (mb[k] - ma[k])
                if isinstance(ma.get(k), (int, float))
                and isinstance(mb.get(k), (int, float))
                else None,
            }
            for k in keys
        },
    }
