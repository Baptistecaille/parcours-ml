"""Projet 1 : tes propres modèles. Remplis ce fichier, puis lance pytest tests/test_p01.py -v.

Chaque `raise NotImplementedError` est à remplacer par ton code.
Tu as droit à NumPy, mais pas à scikit-learn (sauf pour le bonus, tout en bas).
"""
from __future__ import annotations

import numpy as np

# ---------------------------------------------------------------- 1. fonctions


def rmse(y_vrai, y_predit) -> float:
    """Racine de l'erreur quadratique moyenne. Lève ValueError si les tailles diffèrent."""
    raise NotImplementedError


def mae(y_vrai, y_predit) -> float:
    """Erreur absolue moyenne. Lève ValueError si les tailles diffèrent."""
    raise NotImplementedError


def decouper(X, y, part_test: float = 0.2, graine: int = 0):
    """Mélange les lignes (avec np.random.default_rng(graine)), puis renvoie X_app, X_test, y_app, y_test.

    Le test contient round(len(X) * part_test) lignes. Même graine, même découpage.
    """
    raise NotImplementedError


def plis(n: int, k: int = 5, graine: int = 0) -> list[tuple[np.ndarray, np.ndarray]]:
    """Découpe range(n) en k plis : une liste de k couples (indices d'apprentissage, indices de validation).

    Chaque indice est dans la validation d'exactement un pli. Astuce : np.array_split.
    """
    raise NotImplementedError


# ---------------------------------------------------------------- 2. la classe abstraite


class Modele:  # À faire : en faire une classe abstraite (module abc)
    """Le contrat de tous les modèles du projet : apprendre, prédire, se noter.

    - fit(X, y) et predict(X) sont abstraites : chaque modèle les écrit à sa façon.
    - score(X, y) est concrète et partagée : elle renvoie -rmse(y, self.predict(X)).
    """


# ---------------------------------------------------------------- 3. les classes filles


class ModeleMoyenne:  # À faire : hériter de Modele
    """Prédit toujours la moyenne de y vue à l'apprentissage. fit range cette moyenne dans self.moyenne_."""


class KPlusProchesVoisins:  # À faire : hériter de Modele
    """Prédit la moyenne de y chez les k voisins les plus proches (distance euclidienne).

    __init__(self, k=5) range k dans self.k et lève ValueError si k < 1.
    """


class RegressionLineaire:  # À faire : hériter de Modele
    """Moindres carrés : y ≈ X @ self.coef_ + self.ordonnee_. Astuce : np.linalg.lstsq."""


# ---------------------------------------------------------------- 4. le duel à la main


def mini_duel(modeles: dict, X, y, k: int = 5, graine: int = 0) -> list[tuple[str, float, float]]:
    """Valide chaque modèle sur les mêmes k plis (ta fonction plis).

    Renvoie une liste de (nom, rmse moyen, écart-type des rmse), du meilleur (plus petit rmse) au moins bon.
    """
    raise NotImplementedError


# ---------------------------------------------------------------- 5. bonus : compatible scikit-learn
# Écris ici une classe KPlusProchesVoisinsSklearn(RegressorMixin, BaseEstimator) qui réutilise
# ta classe KPlusProchesVoisins, puis fais-la entrer dans parcours.duel.duel contre KNeighborsRegressor.
