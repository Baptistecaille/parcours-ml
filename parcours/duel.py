"""Le duel : comparer plusieurs modèles avec le même protocole."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import check_cv, cross_validate


def duel(models: dict, X, y, cv, scoring: str, seed: int = 0, groups=None) -> pd.DataFrame:
    """Valide chaque modèle sur les mêmes découpages et le classe du meilleur au pire.

    Une ligne par modèle : mean, std (sur les plis), fit_seconds (moyenne par pli).
    Les découpages sont identiques pour tous les modèles et fixés par `seed`.
    `groups` (optionnel) : une valeur par ligne ; les lignes du même groupe ne sont jamais séparées (avec un `cv` de type GroupKFold).
    """
    if isinstance(cv, int):
        from sklearn.model_selection import KFold, StratifiedKFold

        is_class = len(np.unique(y)) < 20 and np.issubdtype(np.asarray(y).dtype, np.integer)
        cv = (StratifiedKFold if is_class else KFold)(cv, shuffle=True, random_state=seed)
    folds = list(check_cv(cv, y).split(X, y, groups))
    rows = {}
    for name, model in models.items():
        r = cross_validate(clone(model), X, y, cv=folds, scoring=scoring)
        rows[name] = {
            "mean": r["test_score"].mean(),
            "std": r["test_score"].std(),
            "fit_seconds": r["fit_time"].mean(),
        }
    return pd.DataFrame.from_dict(rows, orient="index").sort_values("mean", ascending=False)


def baseline_score(y, task: str) -> float:
    """Score du modèle le plus bête : la moyenne (régression, RMSE) ou la classe majoritaire (précision)."""
    y = np.asarray(y)
    if task == "regression":
        return float(np.sqrt(np.mean((y - y.mean()) ** 2)))
    if task == "classification":
        _, counts = np.unique(y, return_counts=True)
        return float(counts.max() / counts.sum())
    raise ValueError(f"tâche inconnue : {task!r}")
