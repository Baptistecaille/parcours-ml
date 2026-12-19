"""Tests du projet 1 : ils vérifient TON fichier projets/01_objets/mes_modeles.py.

Ils échouent tant que tu n'as pas écrit tes fonctions et tes classes : c'est normal, c'est le but.
(Pour vérifier le corrigé à la place : PARCOURS_CORRIGE=1 pytest tests/test_p01.py)
"""
import importlib.util
import inspect
import os
from abc import ABC
from pathlib import Path

import numpy as np
import pytest

DOSSIER = Path(__file__).resolve().parents[1] / "projets" / "01_objets"
FICHIER = "corrige_modeles.py" if os.environ.get("PARCOURS_CORRIGE") else "mes_modeles.py"


def _charger():
    spec = importlib.util.spec_from_file_location("mes_modeles", DOSSIER / FICHIER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


m = _charger()

X = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [5.0, 5.0], [6.0, 5.0], [5.0, 6.0]])
Y = np.array([1.0, 1.0, 1.0, 10.0, 10.0, 10.0])


# --- fonctions

def test_rmse_et_mae():
    assert m.rmse([10, 20, 30], [12, 18, 33]) == pytest.approx(2.3805, abs=1e-4)
    assert m.mae([10, 20, 30], [12, 18, 33]) == pytest.approx(7 / 3)
    assert m.rmse([1, 2], [1, 2]) == 0


def test_rmse_refuse_des_tailles_differentes():
    with pytest.raises(ValueError):
        m.rmse([1, 2, 3], [1, 2])


def test_decouper_garde_toutes_les_lignes_sans_doublon():
    Xa, Xt, ya, yt = m.decouper(np.arange(20).reshape(10, 2), np.arange(10), part_test=0.3, graine=1)
    assert len(Xt) == 3 and len(Xa) == 7
    assert sorted(np.concatenate([ya, yt]).tolist()) == list(range(10))
    assert (Xa[:, 0] / 2 == ya).all()  # chaque ligne garde sa cible


def test_decouper_est_reproductible():
    a = m.decouper(np.arange(40).reshape(20, 2), np.arange(20), graine=3)
    b = m.decouper(np.arange(40).reshape(20, 2), np.arange(20), graine=3)
    assert all((u == v).all() for u, v in zip(a, b))


def test_plis_couvrent_chaque_ligne_une_fois_en_validation():
    p = m.plis(10, k=3, graine=0)
    assert len(p) == 3
    validation = np.concatenate([val for _, val in p])
    assert sorted(validation.tolist()) == list(range(10))
    for app, val in p:
        assert set(app).isdisjoint(val) and len(app) + len(val) == 10


# --- la classe abstraite

def test_modele_est_une_classe_abstraite():
    assert issubclass(m.Modele, ABC)
    with pytest.raises(TypeError):
        m.Modele()


def test_une_classe_fille_sans_predict_ne_peut_pas_etre_creee():
    class Incomplet(m.Modele):
        def fit(self, X, y):
            return self

    with pytest.raises(TypeError):
        Incomplet()


def test_score_est_partage_par_toutes_les_classes_filles():
    assert "score" not in vars(m.ModeleMoyenne)  # hérité, pas réécrit
    modele = m.ModeleMoyenne().fit(X, Y)
    assert modele.score(X, Y) == pytest.approx(-4.5)


# --- les classes filles

@pytest.mark.parametrize("classe", ["ModeleMoyenne", "KPlusProchesVoisins", "RegressionLineaire"])
def test_chaque_modele_herite_de_modele_et_fit_renvoie_self(classe):
    cls = getattr(m, classe)
    assert issubclass(cls, m.Modele) and not inspect.isabstract(cls)
    modele = cls()
    assert modele.fit(X, Y) is modele
    assert np.asarray(modele.predict(X)).shape == (len(X),)


def test_modele_moyenne():
    assert np.allclose(m.ModeleMoyenne().fit(X, Y).predict(X[:2]), 5.5)


def test_k_plus_proches_voisins():
    modele = m.KPlusProchesVoisins(k=3).fit(X, Y)
    assert np.allclose(modele.predict([[0.2, 0.2], [5.5, 5.5]]), [1.0, 10.0])
    assert modele.k == 3
    with pytest.raises(ValueError):
        m.KPlusProchesVoisins(k=0)


def test_regression_lineaire_retrouve_une_droite():
    Xl = np.array([[0.0], [1.0], [2.0], [3.0]])
    modele = m.RegressionLineaire().fit(Xl, 2 * Xl[:, 0] + 1)
    assert modele.coef_ == pytest.approx([2.0])
    assert modele.ordonnee_ == pytest.approx(1.0)
    assert modele.predict([[10.0]]) == pytest.approx([21.0])


# --- le duel à la main

def test_mini_duel_classe_du_meilleur_au_moins_bon():
    rng = np.random.default_rng(0)
    Xd = rng.normal(size=(60, 2))
    yd = 3 * Xd[:, 0] - Xd[:, 1] + rng.normal(scale=0.1, size=60)
    resultats = m.mini_duel({"moyenne": m.ModeleMoyenne(), "lineaire": m.RegressionLineaire()}, Xd, yd, k=5)
    assert [nom for nom, _, _ in resultats] == ["lineaire", "moyenne"]
    assert all(ecart >= 0 for _, _, ecart in resultats)
    assert resultats == m.mini_duel({"moyenne": m.ModeleMoyenne(), "lineaire": m.RegressionLineaire()}, Xd, yd, k=5)
