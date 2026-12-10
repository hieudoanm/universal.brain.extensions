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


def test_label_source_index(tmp_path, embedding):
    rec = runner.run_experiment(
        str(tmp_path),
        str(embedding),
        label_source="index",
        model="svc",
        split="block",
    )
    assert rec["label_source"] == "index"
    assert rec["n_labels"] == 40  # every window its own label → regression? no:
    # 'w0'..'w39' are strings, ≤50 uniq → still classification
    assert rec["is_classification"]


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


def test_cv_fallback_when_groups_fewer_than_folds(tmp_path, embedding):
    groups = ["g1"] * 20 + ["g2"] * 20  # 2 groups < 3 folds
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
    assert rec["cv"]["kind"] == "kfold"
    assert any("fell back" in w for w in rec["warnings"])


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
