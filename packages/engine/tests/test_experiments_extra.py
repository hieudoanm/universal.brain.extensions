import json

import numpy as np
import pytest

sklearn = pytest.importorskip("sklearn")

from universal_brain_engine.experiments import runner


@pytest.fixture()
def embedding(tmp_path):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, 16))
    p = tmp_path / "rec__tiny__eeg_mean.npy"
    np.save(p, X.astype(np.float32))
    return p


def labels_alt(n=40):
    return ["A" if i % 2 == 0 else "B" for i in range(n)]


def test_label_source_index_is_synthetic(tmp_path, embedding):
    rec = runner.run_experiment(
        str(tmp_path),
        str(embedding),
        label_source="index",
        model="svc",
        split="block",
    )
    # 'index' is a deprecated alias — canonical name is 'synthetic'
    assert rec["label_source"] == "synthetic"
    assert rec["synthetic"] is True
    assert rec["n_labels"] == 40  # every window its own label
    assert rec["is_classification"]
    assert any("synthetic" in w for w in rec["warnings"])


def test_label_source_synthetic_direct(tmp_path, embedding):
    rec = runner.run_experiment(
        str(tmp_path),
        str(embedding),
        label_source="synthetic",
        model="svc",
        split="block",
    )
    assert rec["label_source"] == "synthetic"
    assert rec["synthetic"] is True


def test_explicit_labels_not_synthetic(tmp_path, embedding):
    rec = runner.run_experiment(
        str(tmp_path),
        str(embedding),
        labels=labels_alt(),
        label_source="none",
        model="svc",
        split="block",
    )
    assert rec["synthetic"] is False
    assert rec["task"] == "classification"
    assert rec["event_policy"] == "majority_overlap"


def test_labels_from_npy_file(tmp_path, embedding):
    lab = tmp_path / "labels.npy"
    np.save(lab, np.array(labels_alt()))
    rec = runner.run_experiment(
        str(tmp_path),
        str(embedding),
        labels=str(lab),
        label_source="none",
        model="svc",
        split="block",
    )
    assert rec["n_windows"] == 40
    assert rec["n_labels"] == 2


def test_labels_from_text_file(tmp_path, embedding):
    lab = tmp_path / "labels.txt"
    lab.write_text("\n".join(labels_alt()) + "\n")
    rec = runner.run_experiment(
        str(tmp_path),
        str(embedding),
        labels=str(lab),
        label_source="none",
        model="svc",
        split="block",
    )
    assert rec["n_windows"] == 40


def test_labels_file_missing(tmp_path, embedding):
    with pytest.raises(FileNotFoundError, match="labels file not found"):
        runner.run_experiment(
            str(tmp_path),
            str(embedding),
            labels=str(tmp_path / "nope.npy"),
            label_source="none",
        )


def test_regression_rejects_non_numeric_labels(tmp_path, embedding):
    with pytest.raises(ValueError, match="regression estimator"):
        runner.run_experiment(
            str(tmp_path),
            str(embedding),
            model="linear_regression",
            labels=labels_alt(),
            label_source="none",
        )


def test_classification_accepts_numeric_labels(tmp_path, embedding):
    y = [i % 3 for i in range(40)]
    rec = runner.run_experiment(
        str(tmp_path),
        str(embedding),
        model="logistic_regression",
        labels=y,
        label_source="none",
        split="block",
    )
    assert rec["is_classification"] is True
    assert rec["n_labels"] == 3


def test_unknown_model_rejected_early(tmp_path, embedding):
    with pytest.raises(ValueError, match="unknown model"):
        runner.run_experiment(
            str(tmp_path),
            str(embedding),
            model="gradient_boosted_trees",
            labels=labels_alt(),
            label_source="none",
        )


def test_unknown_event_policy_rejected(tmp_path, embedding):
    with pytest.raises(ValueError, match="event_policy"):
        runner.run_experiment(
            str(tmp_path),
            str(embedding),
            labels=labels_alt(),
            label_source="none",
            event_policy="bogus",
        )


def test_assign_labels_policies():
    # point events at t=1 (A) and t=2.5 (B); window [0,4) dur 4
    events = [(1.0, 1.0, "A"), (2.5, 2.5, "B")]
    starts = [0.0]
    assert runner._assign_labels(events, starts, 4.0, "onset") == ["A"]
    assert runner._assign_labels(events, starts, 4.0, "overlap") == ["A"]
    assert runner._assign_labels(events, starts, 4.0, "nearest") == ["B"]
    # majority: tie 1-1 → deterministic label-name tiebreak → "B"
    assert runner._assign_labels(events, starts, 4.0, "majority_overlap") == ["B"]


def test_assign_labels_duration_events():
    # annotation B spans [1,3); A is a point at 0.5 — window [0,4)
    events = [(0.5, 0.5, "A"), (1.0, 3.0, "B")]
    starts = [0.0]
    # overlap: B covers 2s vs A's point → B
    assert runner._assign_labels(events, starts, 4.0, "overlap") == ["B"]
    # majority_overlap: B overlap 2.0 > A 1.0 → B
    assert runner._assign_labels(events, starts, 4.0, "majority_overlap") == ["B"]


def test_assign_labels_boundaries_and_missing():
    events = [(4.0, 4.0, "edge")]  # onset exactly at window end → excluded
    starts = [0.0]
    assert runner._assign_labels(events, starts, 4.0, "onset") == [None]
    events2 = [(0.0, 0.0, "start")]  # onset exactly at window start → included
    assert runner._assign_labels(events2, starts, 4.0, "onset") == ["start"]
    assert runner._assign_labels([], starts, 4.0, "onset") == [None]


def test_labels_required_error(tmp_path, embedding):
    with pytest.raises(ValueError, match="labels required"):
        runner.run_experiment(
            str(tmp_path),
            str(embedding),
            label_source="none",
        )


def test_label_count_mismatch(tmp_path, embedding):
    with pytest.raises(ValueError, match="label count"):
        runner.run_experiment(
            str(tmp_path),
            str(embedding),
            labels=["A", "B"],
            label_source="none",
        )


def test_single_label_rejected(tmp_path, embedding):
    with pytest.raises(ValueError, match="≥2 distinct labels"):
        runner.run_experiment(
            str(tmp_path),
            str(embedding),
            labels=["A"] * 40,
            label_source="none",
        )


def test_unlabelled_windows_dropped(tmp_path, embedding):
    labels = labels_alt()
    labels[::4] = [None] * 10  # drop every 4th
    rec = runner.run_experiment(
        str(tmp_path),
        str(embedding),
        labels=labels,
        label_source="none",
        split="block",
    )
    assert rec["n_dropped"] == 10
    assert rec["n_windows"] == 30
    assert any("dropped" in w for w in rec["warnings"])


def test_numeric_labels_run_regression_metrics(tmp_path, embedding):
    y = [float(i % 5) for i in range(40)]
    rec = runner.run_experiment(
        str(tmp_path),
        str(embedding),
        model="linear_regression",
        labels=y,
        label_source="none",
        split="random",
        seed=0,
    )
    assert rec["is_classification"] is False
    assert "r2" in rec["metrics"] and "mae" in rec["metrics"]


def test_group_split_requires_two_groups(tmp_path, embedding):
    with pytest.raises(ValueError, match="≥2 distinct group"):
        runner.run_experiment(
            str(tmp_path),
            str(embedding),
            labels=labels_alt(),
            groups=["only"] * 40,
            split="group",
            label_source="none",
        )


def test_cv_folds(tmp_path, embedding):
    rec = runner.run_experiment(
        str(tmp_path),
        str(embedding),
        labels=labels_alt(),
        label_source="none",
        split="random",
        seed=0,
        cv_folds=3,
    )
    assert rec["cv"]["folds"] == 3
    assert len(rec["cv"]["scores"]) == 3
    assert "mean" in rec["cv"]


def test_embargo_block_split(tmp_path, embedding):
    rec = runner.run_experiment(
        str(tmp_path),
        str(embedding),
        labels=labels_alt(),
        label_source="none",
        split="block",
        test_size=0.25,
        embargo_windows=3,
    )
    # 40 windows, test_size 0.25 → test starts at 30; embargo drops
    # train indices 27-29, so train shrinks from 30 to 27.
    assert rec["train_size"] == 27
    assert rec["test_size_actual"] == 10
    assert rec["embargo_windows"] == 3
    assert any("embargo" in w for w in rec["warnings"])


def test_embargo_warns_on_non_block(tmp_path, embedding):
    rec = runner.run_experiment(
        str(tmp_path),
        str(embedding),
        labels=labels_alt(),
        label_source="none",
        split="random",
        seed=0,
        embargo_windows=2,
    )
    assert any("embargo" in w for w in rec["warnings"])


def test_cv_uses_group_folds(tmp_path, embedding):
    # 4 groups ≥ 2 folds → GroupKFold path (labels alternate → clf).
    groups = [f"g{i % 4}" for i in range(40)]
    rec = runner.run_experiment(
        str(tmp_path),
        str(embedding),
        labels=labels_alt(),
        groups=groups,
        label_source="none",
        split="group",
        cv_folds=2,
    )
    assert rec["cv"]["kind"] == "group"
    assert rec["cv"]["folds"] == 2


def test_cv_folds_reduced_to_group_count(tmp_path, embedding):
    # 2 groups < 3 requested folds → group CV reduced to 2 folds (valid
    # leave-one-group-out style), never a silent kfold fallback.
    groups = ["g1"] * 20 + ["g2"] * 20
    rec = runner.run_experiment(
        str(tmp_path),
        str(embedding),
        labels=labels_alt(),
        groups=groups,
        label_source="none",
        split="random",
        seed=0,
        cv_folds=3,
    )
    assert rec["cv"]["kind"] == "group"
    assert rec["cv"]["folds"] == 2
    assert rec["cv"]["requested_folds"] == 3
    assert any("reduced" in w for w in rec["warnings"])


def test_cv_kfold_warns_when_single_group(tmp_path, embedding):
    rec = runner.run_experiment(
        str(tmp_path),
        str(embedding),
        labels=labels_alt(),
        groups=["only"] * 40,
        label_source="none",
        split="random",
        seed=0,
        cv_folds=3,
    )
    assert rec["cv"]["kind"] == "kfold"
    assert any("non-grouped" in w for w in rec["warnings"])


def test_unknown_model_rejected(tmp_path, embedding):
    with pytest.raises(ValueError, match="unknown model"):
        runner._make_model("gradient_boosted_trees", 0)


def test_list_experiments_skips_corrupt(tmp_path, embedding):
    runner.run_experiment(
        str(tmp_path),
        str(embedding),
        labels=labels_alt(),
        label_source="none",
    )
    exp_dir = tmp_path / "experiments"
    (exp_dir / "exp_broken.json").write_text("{not json")
    recs = runner.list_experiments(str(tmp_path))
    assert len(recs) == 1
    assert recs[0]["record_path"].endswith(".json")


def test_list_experiments_empty(tmp_path):
    assert runner.list_experiments(str(tmp_path)) == []
    # and an existing-but-empty dir
    (tmp_path / "experiments").mkdir()
    assert runner.list_experiments(str(tmp_path)) == []


def test_event_labels_no_annotations(tmp_path):
    # _event_labels on a fif with no events/annotations → all None
    mne = pytest.importorskip("mne")
    sf = 100.0
    t = np.arange(int(1 * sf)) / sf
    info = mne.create_info(["A"], sf, "eeg")
    raw = mne.io.RawArray(np.zeros((1, len(t))), info)
    p = tmp_path / "quiet.fif"
    raw.save(p, overwrite=True)
    labels = runner._event_labels(str(p), [0.0, 0.5], 8.0)
    assert labels == [None, None]


def test_meta_for_missing_meta(tmp_path):
    p = tmp_path / "x_mean.npy"
    np.save(p, np.zeros((2, 3)))
    assert runner._meta_for(p) == {}


def test_meta_for_reads_sidecar(tmp_path):
    pooled = tmp_path / "r__tiny__eeg_mean.npy"
    np.save(pooled, np.zeros((2, 3)))
    (tmp_path / "r__tiny__eeg_meta.json").write_text(json.dumps({"starts": [0.0]}))
    assert runner._meta_for(pooled) == {"starts": [0.0]}


def test_experiments_compare(tmp_path):
    from universal_brain_engine.experiments import runner

    emb = tmp_path / "emb_mean.npy"
    np.save(emb, np.random.default_rng(0).normal(size=(12, 8)))
    ra = runner.run_experiment(str(tmp_path), str(emb), seed=0, label_source="index")
    rb = runner.run_experiment(str(tmp_path), str(emb), seed=1, label_source="index")
    diff = runner.compare(str(tmp_path), ra["id"], rb["id"])
    assert diff["a"]["id"] == ra["id"]
    assert "accuracy" in diff["metrics"] or diff["metrics"]


# ---- §5.2 explicit validation strategies ----------------------------------


def _groups(subjects=("s1", "s2", "s3", "s4")):
    # 40 windows, 10 per subject
    return [g for g in subjects for _ in range(10)]


def test_validation_group_kfold_records_assignments(tmp_path, embedding):
    rec = runner.run_experiment(
        str(tmp_path),
        str(embedding),
        labels=labels_alt(),
        groups=_groups(),
        validation="group_kfold",
        model="svc",
    )
    assert rec["validation"]["requested"] == "group_kfold"
    assert rec["validation"]["strategy"] == "group_kfold"
    assert rec["split"] == "group"
    assert rec["cv"]["kind"] == "group_kfold"
    # assignments recorded: holdout + per-fold test indices
    assert len(rec["validation"]["train_indices"]) > 0
    assert len(rec["validation"]["test_indices"]) > 0
    assert len(rec["cv"]["fold_test_indices"]) == rec["cv"]["folds"]
    # no subject leaks across holdout train/test
    tr_g = {_groups()[i] for i in rec["validation"]["train_indices"]}
    te_g = {_groups()[i] for i in rec["validation"]["test_indices"]}
    assert tr_g.isdisjoint(te_g)


def test_validation_group_kfold_requires_groups(tmp_path, embedding):
    with pytest.raises(ValueError, match="group ids"):
        runner.run_experiment(
            str(tmp_path),
            str(embedding),
            labels=labels_alt(),
            validation="group_kfold",
            model="svc",
        )


def test_validation_group_fails_with_one_group(tmp_path, embedding):
    with pytest.raises(ValueError, match="group ids"):
        runner.run_experiment(
            str(tmp_path),
            str(embedding),
            labels=labels_alt(),
            groups=["only"] * 40,
            validation="group",
            model="svc",
        )


def test_validation_stratified_rejects_regression(tmp_path, embedding):
    with pytest.raises(ValueError, match="classification"):
        runner.run_experiment(
            str(tmp_path),
            str(embedding),
            labels=list(range(40)),
            validation="stratified",
            model="linear_regression",
        )


def _nonoverlap_meta(pooled, n=40, duration=8.0):
    """Sidecar meta with hop == duration → windows do not overlap."""
    meta = pooled.name.replace("_mean.npy", "_meta.json")
    pooled.with_name(meta).write_text(
        json.dumps(
            {
                "starts": [i * duration for i in range(n)],
                "duration": duration,
                "recording": None,
            }
        )
    )


def test_validation_temporal_uses_block_and_embargo(tmp_path, embedding):
    _nonoverlap_meta(embedding)
    rec = runner.run_experiment(
        str(tmp_path),
        str(embedding),
        labels=labels_alt(),
        validation="temporal",
        embargo_windows=2,
        model="svc",
    )
    assert rec["split"] == "block"
    assert rec["validation"]["strategy"] == "temporal"
    assert rec["validation"]["temporal_overlap_safe"] is True
    tr = rec["validation"]["train_indices"]
    te = rec["validation"]["test_indices"]
    assert max(tr) < min(te)


def test_temporal_validation_fails_on_insufficient_embargo(tmp_path, embedding):
    """§7.8: overlapping windows + too-small embargo → explicit failure."""
    # default meta: 8 s windows at 1 s hop → need embargo ≥ 7
    with pytest.raises(ValueError, match="embargo_windows"):
        runner.run_experiment(
            str(tmp_path),
            str(embedding),
            labels=labels_alt(),
            validation="temporal",
            embargo_windows=2,
            model="svc",
        )
    # sufficient embargo passes and is recorded safe
    rec = runner.run_experiment(
        str(tmp_path),
        str(embedding),
        labels=labels_alt(),
        validation="temporal",
        embargo_windows=7,
        model="svc",
    )
    assert rec["validation"]["temporal_overlap_safe"] is True


def test_block_split_warns_on_insufficient_embargo(tmp_path, embedding):
    """Implicit block split warns loudly instead of failing."""
    rec = runner.run_experiment(
        str(tmp_path),
        str(embedding),
        labels=labels_alt(),
        model="svc",
        split="block",
        embargo_windows=0,
    )
    assert rec["validation"]["temporal_overlap_safe"] is False
    assert any("embargo_windows" in w for w in rec["warnings"])


def test_cv_exploratory_flag_and_grouping_record(tmp_path, embedding):
    """§7.5/7.7: non-grouped CV is marked exploratory; grouping is recorded."""
    rec = runner.run_experiment(
        str(tmp_path),
        str(embedding),
        labels=labels_alt(),
        model="svc",
        cv_folds=3,
    )
    assert rec["cv"]["kind"] == "kfold"
    assert rec["cv"]["exploratory"] is True
    assert rec["cv"]["n_groups"] == 1
    assert "fold_train_indices" in rec["cv"]
    assert len(rec["cv"]["fold_train_indices"]) == rec["cv"]["folds"]
    v = rec["validation"]
    assert v["grouping"] == "implicit single group"
    assert v["n_groups"] == 1


def test_cv_grouped_not_exploratory(tmp_path, embedding):
    rec = runner.run_experiment(
        str(tmp_path),
        str(embedding),
        labels=labels_alt(),
        groups=_groups(),
        model="svc",
        cv_folds=3,
    )
    assert rec["cv"]["exploratory"] is False
    assert rec["cv"]["n_groups"] == 4
    assert rec["validation"]["grouping"] == "explicit groups="


def test_validation_unknown_rejected(tmp_path, embedding):
    with pytest.raises(ValueError, match="unknown validation"):
        runner.run_experiment(
            str(tmp_path),
            str(embedding),
            labels=labels_alt(),
            validation="bogus",
            model="svc",
        )


def test_validation_block_records_assignments(tmp_path, embedding):
    rec = runner.run_experiment(
        str(tmp_path),
        str(embedding),
        labels=labels_alt(),
        model="svc",
        split="block",
    )
    v = rec["validation"]
    assert v["requested"] is None
    assert v["strategy"] == "temporal"
    assert (
        sorted(v["train_indices"] + v["test_indices"])
        == sorted(range(rec["n_windows"]))
        or len(v["train_indices"]) + len(v["test_indices"]) == rec["n_windows"]
    )
