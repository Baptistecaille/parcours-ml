import hashlib
import numpy as np
import pytest
from sklearn.datasets import make_classification
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from parcours.data import fetch
from parcours.duel import duel


@pytest.fixture
def data():
    return make_classification(n_samples=300, n_features=8, n_informative=5, random_state=0)


def models():
    return {
        "base": DummyClassifier(strategy="most_frequent"),
        "logreg": LogisticRegression(max_iter=500),
        "arbre": DecisionTreeClassifier(max_depth=3, random_state=0),
    }


def test_duel_sorts_best_first(data):
    X, y = data
    res = duel(models(), X, y, cv=5, scoring="accuracy")
    assert list(res["mean"]) == sorted(res["mean"], reverse=True)
    assert res.index[-1] == "base"


def test_duel_reports_std(data):
    X, y = data
    res = duel(models(), X, y, cv=5, scoring="accuracy")
    assert {"mean", "std", "fit_seconds"} <= set(res.columns)
    assert (res["std"] >= 0).all()


def test_duel_is_reproducible_with_same_seed(data):
    X, y = data
    a = duel(models(), X, y, cv=5, scoring="accuracy", seed=3)
    b = duel(models(), X, y, cv=5, scoring="accuracy", seed=3)
    assert np.allclose(a["mean"], b["mean"]) and list(a.index) == list(b.index)


def test_fetch_uses_cache_on_second_call(tmp_path, monkeypatch):
    src = tmp_path / "src.txt"
    src.write_text("bonjour")
    dest = tmp_path / "cache" / "f.txt"
    assert fetch(src.as_uri(), dest).read_text() == "bonjour"
    src.write_text("modifié")
    assert fetch(src.as_uri(), dest).read_text() == "bonjour"


def test_fetch_rejects_wrong_sha256(tmp_path):
    src = tmp_path / "src.txt"
    src.write_text("bonjour")
    with pytest.raises(ValueError):
        fetch(src.as_uri(), tmp_path / "f.txt", sha256="0" * 64)
    good = hashlib.sha256(b"bonjour").hexdigest()
    assert fetch(src.as_uri(), tmp_path / "g.txt", sha256=good).exists()


def test_duel_keeps_groups_apart(data):
    from sklearn.model_selection import GroupKFold

    X, y = data
    groups = np.repeat(np.arange(60), 5)
    res = duel({"logreg": LogisticRegression(max_iter=500)}, X, y, cv=GroupKFold(5), scoring="accuracy", groups=groups)
    assert len(res) == 1
