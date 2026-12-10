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

import hashlib
import json
import platform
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

# Explicit task per estimator — the target type is validated against this,
# never inferred silently from the labels (PROMPT.md §4.4).
_MODEL_TASKS = {
    "logistic_regression": "classification",
    "linear_regression": "regression",
    "svc": "classification",
    "random_forest": "classification",
}

EVENT_POLICIES = ("majority_overlap", "onset", "overlap", "nearest")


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


def _recording_events(
    recording: str, include_codes: set[str] | None = None
) -> list[tuple[float, float, str]]:
    """Extract (onset, offset, label) events from a recording.

    Stimulus-channel trigger events become point events (offset == onset);
    MNE annotations keep their duration. Returns [] when neither exists.
    """
    import mne

    from universal_brain_engine.datasets.recordings import _reader_for

    raw = _reader_for(Path(recording))(recording, preload=False)
    stim_triples: list[tuple[float, float, str]] | None = None
    try:
        stim_picks = mne.pick_types(raw.info, stim=True)
        stim_names = [raw.ch_names[i] for i in stim_picks]
        if not stim_names:
            raise ValueError("no stim channels")
        events = mne.find_events(raw, stim_channel=stim_names, verbose="error")
        if len(events) == 0:
            raise ValueError("no events")
        names = [str(int(code)) for code in events[:, 2]]
        if include_codes is not None:
            keep = np.array([n in include_codes for n in names])
            events = events[keep]
            names = [n for n, k in zip(names, keep) if k]
        if len(events) == 0:
            return []
        sfreq = raw.info["sfreq"]
        stim_triples = [
            (float(events[i, 0]) / sfreq, float(events[i, 0]) / sfreq, names[i])
            for i in range(len(events))
        ]
    except Exception:  # noqa: BLE001 — no stim channel/annotations is normal
        stim_triples = None
    if stim_triples:
        return stim_triples
    if raw.annotations and len(raw.annotations.onset):
        return [
            (float(onset), float(onset) + float(dur), str(desc))
            for onset, dur, desc in zip(
                raw.annotations.onset,
                raw.annotations.duration,
                raw.annotations.description,
            )
        ]
    return []


def _assign_labels(
    events: list[tuple[float, float, str]],
    starts: list[float],
    duration: float,
    policy: str,
) -> list[str | None]:
    """Assign one label per window [start, start+duration) — half-open.

    Policies (deterministic; ties break to the earliest event onset, then
    alphabetically for label aggregation):

    - ``majority_overlap`` (default): the label with the greatest total
      event overlap inside the window. Point events (stim triggers, where
      offset == onset) count 1 each when their onset falls inside — this
      reproduces the classic "most frequent event in window" behaviour.
    - ``onset``: label of the earliest event whose onset is inside.
    - ``overlap``: label of the single event with the largest overlap
      (point events score 1 when onset is inside).
    - ``nearest``: among events overlapping the window or with onset
      inside, the one whose onset is closest to the window centre.

    Windows with no qualifying event get ``None`` and are dropped downstream.
    """
    if policy not in EVENT_POLICIES:
        raise ValueError(
            f"unknown event_policy '{policy}' (choose from {EVENT_POLICIES})"
        )
    labels: list[str | None] = []
    for s in starts:
        e = s + duration
        centre = s + duration / 2
        # candidates: overlap > 0, or point/zero-duration onset inside
        cands = []
        for onset, offset, lab in events:
            ov = min(offset, e) - max(onset, s)
            inside = s <= onset < e
            if ov > 0 or inside:
                score = ov if ov > 0 else (1.0 if inside else 0.0)
                cands.append((onset, lab, score))
        if not cands:
            labels.append(None)
            continue
        if policy == "onset":
            labels.append(min(cands, key=lambda c: (c[0], c[1]))[1])
        elif policy == "overlap":
            labels.append(max(cands, key=lambda c: (c[2], -c[0], c[1]))[1])
        elif policy == "nearest":
            labels.append(min(cands, key=lambda c: (abs(c[0] - centre), c[0], c[1]))[1])
        else:  # majority_overlap — aggregate overlap per label
            agg: dict[str, float] = {}
            for _onset, lab, score in cands:
                agg[lab] = agg.get(lab, 0.0) + score
            labels.append(max(agg.items(), key=lambda kv: (kv[1], kv[0]))[0])
    return labels


def _event_labels(
    recording: str,
    starts: list[float],
    duration: float,
    include_codes: set[str] | None = None,
    policy: str = "majority_overlap",
) -> list[str | None]:
    """Assign each window a label from recording events/annotations."""
    events = _recording_events(recording, include_codes=include_codes)
    if not events:
        return [None] * len(starts)
    return _assign_labels(events, starts, duration, policy)


def _load_labels(labels: Any) -> list[Any]:
    """Normalise user-supplied labels to a list.

    Accepts a sequence (list/tuple/ndarray of str/int/float) or a path to a
    label file: ``.npy`` arrays, or one label per line in a text file.
    """
    if isinstance(labels, (str, Path)):
        p = Path(labels)
        if not p.exists():
            raise FileNotFoundError(f"labels file not found: {p}")
        if p.suffix == ".npy":
            return np.load(p, allow_pickle=False).ravel().tolist()
        return [
            line.strip() for line in p.read_text().splitlines() if line.strip() != ""
        ]
    if isinstance(labels, np.ndarray):
        return labels.tolist()
    return list(labels)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _recording_info(recording: str | None) -> dict[str, Any] | None:
    """Best-effort recording provenance for the experiment record."""
    if not recording:
        return None
    p = Path(recording)
    if not p.is_file():
        return {"path": recording, "available": False}
    info: dict[str, Any] = {
        "path": recording,
        "available": True,
        "size_bytes": p.stat().st_size,
    }
    try:
        from universal_brain_engine.datasets import recordings

        meta = recordings.inspect(str(p))
        for key in ("format", "sfreq", "n_channels", "duration_s", "n_annotations"):
            info[key] = meta.get(key)
    except Exception:  # noqa: BLE001 - provenance is best-effort
        info["inspect_error"] = True
    return info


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


_VALIDATIONS = {"random", "stratified", "group", "group_kfold", "temporal"}


def run_experiment(
    project_root: str,
    embedding_path: str,
    model: str = "logistic_regression",
    split: str = "block",
    test_size: float = 0.25,
    seed: int = 0,
    labels: list[Any] | str | np.ndarray | None = None,
    label_source: str = "events",
    include_codes: set[str] | None = None,
    event_policy: str = "majority_overlap",
    groups: list[str] | None = None,
    cv_folds: int = 0,
    embargo_windows: int = 0,
    validation: str | None = None,
    cancel_cb: Any = None,
) -> dict[str, Any]:
    if cancel_cb:
        cancel_cb()
    if model not in _MODELS:
        raise ValueError(f"unknown model '{model}'")
    task = _MODEL_TASKS[model]
    if event_policy not in EVENT_POLICIES:
        raise ValueError(
            f"unknown event_policy '{event_policy}' (choose from {EVENT_POLICIES})"
        )
    # §5.2: explicit validation objective. ``validation`` declares the
    # intended strategy and fails clearly when it cannot be satisfied —
    # it never silently substitutes a weaker split. ``None`` keeps the
    # legacy ``split``/``cv_folds`` behaviour.
    if validation is not None:
        if validation not in _VALIDATIONS:
            raise ValueError(
                f"unknown validation '{validation}' "
                f"(choose from {sorted(_VALIDATIONS)})"
            )
        if validation == "temporal":
            split = "block"
        elif validation in ("group", "group_kfold"):
            split = "group"
        elif validation in ("random", "stratified"):
            split = "random"
    # 'index' is the historical name for synthetic per-window labels — a
    # software smoke test, never a scientific result (PROMPT.md §4.1).
    synthetic = label_source in ("index", "synthetic")
    if label_source == "index":
        label_source = "synthetic"
    pooled = Path(embedding_path)
    X = _load_pooled(str(pooled))
    meta = _meta_for(pooled)
    starts = meta.get("starts", [float(i) for i in range(X.shape[0])])
    duration = meta.get("duration", 8.0)
    recording = meta.get("recording")

    if labels is None:
        if label_source == "events" and recording:
            raw_labels = _event_labels(
                recording,
                starts,
                duration,
                include_codes=include_codes,
                policy=event_policy,
            )
        elif synthetic:
            raw_labels = [f"w{i}" for i in range(X.shape[0])]
        else:
            raise ValueError(
                "labels required (or use label_source='events'/'synthetic')"
            )
    else:
        raw_labels = _load_labels(labels)

    if len(raw_labels) != X.shape[0]:
        raise ValueError(
            f"label count {len(raw_labels)} != embedding windows {X.shape[0]}"
        )

    # Drop unlabelled windows (e.g. rest periods) — alignment preserved.
    keep = [i for i, l in enumerate(raw_labels) if l is not None]
    dropped = X.shape[0] - len(keep)
    X = X[keep]
    y_raw = [raw_labels[i] for i in keep]

    is_clf = task == "classification"
    if is_clf:
        uniq_vals = sorted({str(v) for v in y_raw})
        if len(uniq_vals) < 2:
            raise ValueError("need ≥2 distinct labels for classification")
        y_num = np.array([str(v) for v in y_raw])
    else:
        try:
            y_num = np.array([float(v) for v in y_raw], dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"model '{model}' is a regression estimator — labels must be "
                f"numeric, got e.g. {y_raw[0]!r}"
            ) from exc
        uniq_vals = sorted(set(y_num.tolist()))
    n_unique = len(uniq_vals)
    uniq = [str(v) for v in uniq_vals[:50]]

    grp = np.array(groups)[keep] if groups and len(groups) == len(raw_labels) else None
    if grp is None:
        grp = np.array(["recording"] * len(y_raw))
    n_groups = len(set(grp.tolist()))

    # §5.2 satisfiability — a requested strategy that cannot be honoured
    # fails here, never silently degrades to a weaker split.
    if validation == "stratified" and not is_clf:
        raise ValueError("stratified validation requires classification labels")
    if validation in ("group", "group_kfold") and n_groups < 2:
        raise ValueError(
            f"validation='{validation}' requires ≥2 distinct group ids — "
            "pass groups= with subject/session identifiers"
        )
    if validation == "group_kfold":
        cv_folds = cv_folds or 5
        if is_clf:
            # StratifiedGroupKFold needs every class present in ≥2 groups
            thin = [
                str(c)
                for c in uniq_vals
                if len({grp[i] for i, v in enumerate(y_num) if v == c}) < 2
            ]
            if thin:
                raise ValueError(
                    f"group_kfold cannot stratify: classes {thin} appear in "
                    "fewer than 2 groups"
                )

    train, test, split_warnings = _split(
        len(y_num), split, test_size, seed, y_num, is_clf, grp, embargo_windows
    )

    # §7.8: overlapping windows (hop < duration) share samples — an embargo
    # smaller than the overlap span lets train/test windows contain the
    # same data. Explicit temporal validation fails; implicit block split
    # warns loudly and records the gap.
    hop = None
    if len(starts) > 1:
        diffs = np.diff(np.asarray(starts, dtype=np.float64))
        diffs = diffs[diffs > 0]
        if diffs.size:
            hop = float(np.median(diffs))
    overlap_note = None
    if hop is not None and duration and 0 < hop < duration:
        min_embargo = max(0, int(np.ceil(duration / hop)) - 1)
        if embargo_windows < min_embargo:
            overlap_note = (
                f"embargo_windows={embargo_windows} < {min_embargo} required "
                f"to separate overlapping windows ({duration:g}s window, "
                f"{hop:g}s hop) — train/test may share samples"
            )
            if validation == "temporal":
                raise ValueError(
                    f"{overlap_note} — increase embargo_windows to ≥{min_embargo} "
                    "or use non-overlapping windows"
                )
            split_warnings.append(overlap_note)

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
        effective_folds = cv_folds
        if n_groups > 1:
            # Group-aware CV never silently degrades: reduce folds to the
            # number of independent groups (leave-one-group-out style) when
            # that is scientifically valid, otherwise fall back with a warning.
            if n_groups < cv_folds:
                effective_folds = n_groups
                split_warnings.append(
                    f"cv_folds reduced {cv_folds}→{effective_folds}: only "
                    f"{n_groups} independent groups"
                )
            cv = (
                StratifiedGroupKFold(n_splits=effective_folds)
                if is_clf
                else GroupKFold(n_splits=effective_folds)
            )
            cv_groups = grp
            cv_kind = "group_kfold" if validation == "group_kfold" else "group"
        else:
            split_warnings.append(
                "CV uses non-grouped folds: only one group present — "
                "subject/session independence cannot be verified"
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
        # §7.1–7.3: materialise and validate EVERY fold before any fitting —
        # classification folds need ≥2 classes in train, group folds must
        # show zero train/test group overlap. The validated splits are the
        # exact splits scored (no re-generation drift).
        splits = list(cv.split(X, y_num, groups=cv_groups))
        for fi, (tr, te) in enumerate(splits):
            if te.size == 0:
                raise ValueError(f"cv fold {fi}: empty test split")
            if is_clf and len(set(y_num[tr].tolist())) < 2:
                raise ValueError(
                    f"cv fold {fi}: train split has fewer than 2 classes — "
                    "the fold cannot fit a classifier"
                )
            if cv_groups is not None:
                leak = set(cv_groups[tr].tolist()) & set(cv_groups[te].tolist())
                if leak:
                    raise ValueError(
                        f"cv fold {fi}: group leakage — groups {sorted(leak)[:5]} "
                        "appear in both train and test"
                    )
        scores = cross_val_score(
            cv_model,
            X,
            y_num,
            cv=splits,
            scoring="accuracy" if is_clf else "r2",
        )
        # §5.2/§7.6: record the actual fold assignments, not just the kind.
        fold_assignments = [te.tolist() for _tr, te in splits]
        cv_result = {
            "folds": effective_folds,
            "requested_folds": cv_folds,
            "kind": cv_kind,
            # non-grouped CV is exploratory — it cannot evidence
            # subject/session independence (§7.5)
            "exploratory": cv_kind == "kfold",
            "n_groups": n_groups,
            "scores": scores.tolist(),
            "mean": float(scores.mean()),
            "fold_train_indices": [tr.tolist() for tr, _te in splits],
            "fold_test_indices": fold_assignments,
        }

    warnings_ = list(split_warnings)
    if synthetic:
        warnings_.append(
            "synthetic per-window labels — software smoke test only, "
            "not a scientific evaluation"
        )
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
        "embedding": {
            "path": str(pooled),
            "sha256": _sha256(pooled),
            "model_size": meta.get("model_size"),
            "device": meta.get("device"),
            "windows": meta.get("windows"),
            "tokens_path": meta.get("tokens_path"),
        },
        "recording": recording,
        "recording_info": _recording_info(recording),
        "label_source": label_source,
        "synthetic": bool(synthetic),
        "task": task,
        "event_policy": event_policy,
        "n_windows": len(y_num),
        "n_dropped": int(dropped),
        "n_labels": n_unique,
        "label_names": uniq,
        "is_classification": bool(is_clf),
        "model": model,
        "split": split,
        "validation": {
            "requested": validation,
            "strategy": validation
            or {"block": "temporal", "group": "group"}.get(split, "random"),
            "train_indices": train.tolist(),
            "test_indices": test.tolist(),
            "embargo_windows": int(embargo_windows),
            # §7.7/7.9: grouping evidence + temporal-overlap status are
            # part of the record — independence claims need support.
            "n_groups": n_groups,
            "grouping": (
                "explicit groups=" if groups is not None else "implicit single group"
            ),
            "temporal_overlap_safe": overlap_note is None,
        },
        "test_size": test_size,
        "seed": seed,
        "embargo_windows": int(embargo_windows),
        "train_size": len(train),
        "test_size_actual": len(test),
        "metrics": metrics,
        "cv": cv_result,
        "warnings": warnings_,
        "versions": {
            "python": platform.python_version(),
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
