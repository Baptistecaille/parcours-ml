# %% [markdown]
# # Projet 2 : ce tir sera-t-il un but ? (corrigé)
# Données : StatsBomb Open Data (source : StatsBomb).

# %%
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, log_loss
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from parcours.datasets.tirs import NON_FEATURES, load_shots
from parcours.duel import baseline_score, duel

X, y = load_shots()
print(X.shape, f"| buts : {y.mean():.1%} | précision de « jamais but » : {baseline_score(y, 'classification'):.1%}")

# %% [markdown]
# « Jamais but » a plus de 89 % de précision et ne sert à rien : on juge les probabilités avec l'aire sous la courbe précision-rappel (`average_precision`)
# et la perte logarithmique.
#
# ## Découpage par matchs

# %%
tr, te = next(GroupShuffleSplit(1, test_size=0.2, random_state=0).split(X, y, groups=X.match_id))
Xtr, Xte, ytr, yte = X.iloc[tr], X.iloc[te], y.iloc[tr], y.iloc[te]
gtr = Xtr.match_id
feats = [c for c in X.columns if c not in NON_FEATURES]
simple = ["distance", "angle"]
print(len(Xtr), "tirs pour apprendre,", len(Xte), "pour tester ; matchs en commun :", len(set(gtr) & set(Xte.match_id)))

# %% [markdown]
# ## Penaltys
# Un penalty est marqué dans environ sept cas sur dix : il tire la moyenne vers le haut et fausse l'évaluation de tout le reste.
# Choix : on les **retire**, car ils posent un autre problème (une situation fixe, pas un tir dans le jeu). On le dit dans le rapport.

# %%
pen = "type_Penalty"
print("taux de buts sur penaltys : %.0f%%, hors penaltys : %.1f%%" % (100 * y[X[pen] == 1].mean(), 100 * y[X[pen] == 0].mean()))
mtr, mte = Xtr[pen] == 0, Xte[pen] == 0
Xtr, ytr, gtr, Xte, yte = Xtr[mtr], ytr[mtr], gtr[mtr], Xte[mte], yte[mte]

# %% [markdown]
# ## Le duel (validation croisée par groupes de matchs)

# %%
from sklearn.compose import ColumnTransformer


def sur(cols, model):
    """Restreint un modèle à certaines colonnes."""
    return make_pipeline(ColumnTransformer([("c", "passthrough", cols)]), model)

candidats = {
    "base (taux moyen)": DummyClassifier(strategy="prior"),
    "logistique (distance, angle)": sur(simple, make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))),
    "logistique (tout)": sur(feats, make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))),
    "arbre (profondeur 4)": sur(feats, DecisionTreeClassifier(max_depth=4, min_samples_leaf=20, random_state=0)),
    "gradient boosting": sur(feats, HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=150, random_state=0)),
}
cv = GroupKFold(5)
pr = duel(candidats, Xtr, ytr, cv=cv, scoring="average_precision", groups=gtr)
ll = duel(candidats, Xtr, ytr, cv=cv, scoring="neg_log_loss", groups=gtr)
print("Aire sous la courbe précision-rappel (plus haut = mieux)"); print(pr.round(3))
print("Perte logarithmique, en négatif (plus haut = mieux)"); print(ll.round(3))

# %% [markdown]
# ## Calibration et comparaison avec StatsBomb

# %%
gagnant = pr.index[0]
modele = candidats[gagnant].fit(Xtr, ytr)
p = modele.predict_proba(Xte)[:, 1]
ref = Xte["xg_statsbomb"].values
print(f"Test | {gagnant} : PR-AUC {average_precision_score(yte, p):.3f}, log-loss {log_loss(yte, p):.3f}")
print(f"Test | xG StatsBomb : PR-AUC {average_precision_score(yte, ref):.3f}, log-loss {log_loss(yte, np.clip(ref, 1e-4, 1 - 1e-4)):.3f}")
bins = pd.cut(p, [0, .05, .1, .2, .4, 1])
print(pd.DataFrame({"prédit": p, "observé": yte.values}).groupby(bins, observed=True).agg(prédit=("prédit", "mean"), observé=("observé", "mean"), n=("observé", "size")).round(3))

# %% [markdown]
# Sur le test, notre modèle est moins bon que celui de StatsBomb (PR-AUC 0,274 contre 0,332) : ils disposent de variables que nous n'avons pas utilisées (par exemple la position des défenseurs). En validation, les deux régressions logistiques et le gradient boosting sont à égalité (écarts inférieurs aux écarts-types) : on garde le plus simple. La courbe de calibration est correcte entre 5 % et 40 %, plus fragile pour les très grosses occasions (peu d'exemples).

# %% [markdown]
# ## Le seuil à partir d'un coût
# Rater une vraie occasion coûte 5, signaler une fausse coûte 1. On cherche le seuil sur la **validation**, pas sur le test.

# %%
oof = cross_val_predict(candidats[gagnant], Xtr, ytr, cv=cv, groups=gtr, method="predict_proba")[:, 1]
def cout(y_true, proba, seuil):
    alerte = proba >= seuil
    return 5 * ((~alerte) & (y_true == 1)).sum() + 1 * (alerte & (y_true == 0)).sum()
seuils = np.linspace(0.02, 0.6, 59)
best = seuils[np.argmin([cout(ytr.values, oof, s) for s in seuils])]
print(f"Seuil choisi sur la validation : {best:.2f}")
print(f"Coût sur le test : {cout(yte.values, p, best)} (contre {cout(yte.values, p, 0.5)} avec le seuil 0,5 par défaut)")
