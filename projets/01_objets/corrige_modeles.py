"""Projet 1 : corrigé de mes_modeles.py. À lire seulement une fois ton projet fini."""
from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin

# ---------------------------------------------------------------- fonctions


def rmse(y_vrai, y_predit) -> float:
    """Racine de l'erreur quadratique moyenne."""
    y_vrai, y_predit = np.asarray(y_vrai, dtype=float), np.asarray(y_predit, dtype=float)
    if y_vrai.shape != y_predit.shape:
        raise ValueError(f"tailles différentes : {y_vrai.shape} et {y_predit.shape}")
    return float(np.sqrt(np.mean((y_vrai - y_predit) ** 2)))


def mae(y_vrai, y_predit) -> float:
    """Erreur absolue moyenne."""
    y_vrai, y_predit = np.asarray(y_vrai, dtype=float), np.asarray(y_predit, dtype=float)
    if y_vrai.shape != y_predit.shape:
        raise ValueError(f"tailles différentes : {y_vrai.shape} et {y_predit.shape}")
    return float(np.mean(np.abs(y_vrai - y_predit)))


def decouper(X, y, part_test: float = 0.2, graine: int = 0):
    """Mélange les lignes puis renvoie X_app, X_test, y_app, y_test."""
    if not 0 < part_test < 1:
        raise ValueError("part_test doit être strictement entre 0 et 1")
    X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
    ordre = np.random.default_rng(graine).permutation(len(X))
    n_test = int(round(len(X) * part_test))
    test, app = ordre[:n_test], ordre[n_test:]
    return X[app], X[test], y[app], y[test]


def plis(n: int, k: int = 5, graine: int = 0) -> list[tuple[np.ndarray, np.ndarray]]:
    """Découpe range(n) en k plis : liste de (indices d'apprentissage, indices de validation)."""
    if not 2 <= k <= n:
        raise ValueError("il faut 2 <= k <= n")
    morceaux = np.array_split(np.random.default_rng(graine).permutation(n), k)
    return [(np.concatenate(morceaux[:i] + morceaux[i + 1:]), morceaux[i]) for i in range(k)]


# ---------------------------------------------------------------- classes


class Modele(ABC):
    """Le contrat de tous les modèles du projet : apprendre, prédire, se noter."""

    @abstractmethod
    def fit(self, X, y) -> "Modele":
        """Apprend à partir de X (n lignes, p colonnes) et y (n valeurs). Renvoie self."""

    @abstractmethod
    def predict(self, X) -> np.ndarray:
        """Renvoie une prédiction par ligne de X."""

    def score(self, X, y) -> float:
        """Plus c'est grand, mieux c'est : l'opposé du RMSE."""
        return -rmse(y, self.predict(X))

    def __repr__(self) -> str:
        reglages = ", ".join(f"{k}={v!r}" for k, v in vars(self).items() if not k.endswith("_"))
        return f"{type(self).__name__}({reglages})"


class ModeleMoyenne(Modele):
    """Prédit toujours la moyenne de y vue à l'apprentissage : le modèle de base."""

    def fit(self, X, y):
        self.moyenne_ = float(np.mean(y))
        return self

    def predict(self, X):
        return np.full(len(X), self.moyenne_)


class KPlusProchesVoisins(Modele):
    """Prédit la moyenne de y chez les k voisins les plus proches (distance euclidienne)."""

    def __init__(self, k: int = 5):
        if k < 1:
            raise ValueError("k doit être au moins 1")
        self.k = k

    def fit(self, X, y):
        self.X_ = np.asarray(X, dtype=float)
        self.y_ = np.asarray(y, dtype=float)
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        distances = ((X[:, None, :] - self.X_[None, :, :]) ** 2).sum(axis=2)
        k = min(self.k, len(self.X_))
        voisins = np.argsort(distances, axis=1, kind="stable")[:, :k]
        return self.y_[voisins].mean(axis=1)


class RegressionLineaire(Modele):
    """Moindres carrés : y ≈ X @ coef_ + ordonnee_."""

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        A = np.column_stack([X, np.ones(len(X))])
        solution, *_ = np.linalg.lstsq(A, np.asarray(y, dtype=float), rcond=None)
        self.coef_, self.ordonnee_ = solution[:-1], float(solution[-1])
        return self

    def predict(self, X):
        return np.asarray(X, dtype=float) @ self.coef_ + self.ordonnee_


# ---------------------------------------------------------------- le duel à la main


def mini_duel(modeles: dict[str, Modele], X, y, k: int = 5, graine: int = 0) -> list[tuple[str, float, float]]:
    """Valide chaque modèle sur les mêmes k plis. Renvoie (nom, rmse moyen, écart-type), du meilleur au moins bon."""
    X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
    resultats = []
    for nom, modele in modeles.items():
        erreurs = [rmse(y[val], modele.fit(X[app], y[app]).predict(X[val])) for app, val in plis(len(X), k, graine)]
        resultats.append((nom, float(np.mean(erreurs)), float(np.std(erreurs))))
    return sorted(resultats, key=lambda r: r[1])


# ---------------------------------------------------------------- bonus : compatible scikit-learn


class KPlusProchesVoisinsSklearn(RegressorMixin, BaseEstimator):
    """Même modèle, mais avec le contrat complet de scikit-learn : il peut entrer dans parcours.duel.duel."""

    def __init__(self, k: int = 5):
        self.k = k

    def fit(self, X, y):
        self.modele_ = KPlusProchesVoisins(self.k).fit(X, y)
        return self

    def predict(self, X):
        return self.modele_.predict(X)
