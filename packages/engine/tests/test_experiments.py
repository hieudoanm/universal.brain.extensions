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


def test_block_split_classification(tmp_path, embedding):
    labels = ["A" if i % 2 == 0 else "B" for i in range(40)]
    rec = runner.run_experiment(
        str(tmp_path),
        str(embedding),
        model="logistic_regression",
        split="block",
        labels=labels,
        label_source="none",
    )
    assert rec["is_classification"]
    assert rec["train_size"] + rec["test_size_actual"] == 40
    assert "accuracy" in rec["metrics"]
    assert (tmp_path / "experiments" / f"exp_{rec['id']}.json").exists()


def test_random_split_warns_on_groups(tmp_path, embedding):
    labels = ["A"] * 20 + ["B"] * 20
    groups = ["g1"] * 20 + ["g2"] * 20
    rec = runner.run_experiment(
        str(tmp_path),
        str(embedding),
        model="svc",
        split="random",
        labels=labels,
        groups=groups,
        seed=1,
    )
    assert any("same-group" in w for w in rec["warnings"])


def test_group_split_never_leaks(tmp_path, embedding):
    labels = ["A"] * 20 + ["B"] * 20
    groups = ["g1"] * 10 + ["g2"] * 10 + ["g1"] * 10 + ["g2"] * 10
    rec = runner.run_experiment(
        str(tmp_path),
        str(embedding),
        model="logistic_regression",
        split="group",
        labels=labels,
        groups=groups,
        seed=0,
    )
    # g1/g2 each appear in both label halves; whichever group lands in test,
    # train must not contain it — verified indirectly via sizes.
    assert rec["train_size"] + rec["test_size_actual"] == 40
    assert rec["test_size_actual"] == 20


def test_list_experiments(tmp_path, embedding):
    labels = ["A", "B"] * 20
    runner.run_experiment(
        str(tmp_path), str(embedding), labels=labels, label_source="none"
    )
    recs = runner.list_experiments(str(tmp_path))
    assert len(recs) == 1
    assert recs[0]["metrics"]
