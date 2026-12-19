# %% [markdown]
# # Exemple de projet final : un coureur de l'UTMB va-t-il abandonner ?
# Ce notebook n'est pas un corrigé : c'est un exemple de niveau attendu, sur un sujet que tu peux reprendre ou ignorer.

# %%
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, log_loss
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from parcours.datasets.trail import FIRST_YEAR_WITH_DNF, add_history, load_utmb
from parcours.duel import duel

d = add_history(load_utmb())
print("abandons enregistrés à partir de", FIRST_YEAR_WITH_DNF)
print(d.groupby("year").finished.agg(["size", lambda s: 1 - s.mean()]).rename(columns={"<lambda_0>": "taux d'abandon"}).round(2).T.to_string())

# %% [markdown]
# Avant 2017 il n'y a aucun abandon dans les données (seuls les arrivants sont listés) : on garde 2017-2024. Le taux d'abandon varie de 31 % à 39 % selon les années
# (météo, parcours modifié) : ce que **le profil d'un coureur** ne peut pas expliquer.

# %%
d = d[d.year >= FIRST_YEAR_WITH_DNF].copy()
d["abandon"] = 1 - d["finished"]
age = {"20-34": 27, "35-39": 37, "40-44": 42, "45-49": 47, "50-54": 52, "55-59": 57, "60-64": 62, "65-69": 67, "70-74": 72, "75-79": 77, "80+": 82}
d["age"] = d["age_group"].map(age)
top = d["country"].value_counts().head(10).index
d["pays"] = d["country"].where(d["country"].isin(top), "autre")
d["homme"] = (d["gender"] == "H").astype(int)
d["premier_depart"] = (d["prev_starts"] == 0).astype(int)

profil = ["homme", "age", "pays"]
histo = ["prev_starts", "prev_finish_rate", "prev_best_seconds", "premier_depart"]
train, test = d[d.year < 2024], d[d.year == 2024]
print(len(train), "lignes pour apprendre (2017-2023),", len(test), "pour tester (2024)")

# %% [markdown]
# ## Le duel, validé « une édition à la fois »
# On apprend sur les autres éditions et on teste sur celle qu'on a laissée de côté : c'est la situation réelle (prévoir une édition future).

# %%
def prep(cols_num, cols_cat):
    return ColumnTransformer([("n", make_pipeline(__import__("sklearn.impute", fromlist=["SimpleImputer"]).SimpleImputer(strategy="median"), StandardScaler()), cols_num),
                              ("c", OneHotEncoder(handle_unknown="ignore"), cols_cat)])

candidats = {
    "base (taux moyen)": DummyClassifier(strategy="prior"),
    "logistique, profil": make_pipeline(prep(["homme", "age"], ["pays"]), LogisticRegression(max_iter=1000)),
    "logistique, profil + historique": make_pipeline(prep(["homme", "age", "prev_starts", "prev_finish_rate", "prev_best_seconds", "premier_depart"], ["pays"]), LogisticRegression(max_iter=1000)),
    "gradient boosting, profil + historique": HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=150, random_state=0),
}
Xtr = train[profil + histo].copy()
Xtr_gb = Xtr.assign(pays=Xtr["pays"].astype("category"))
ytr = train["abandon"]
logo = LeaveOneGroupOut()
res_pr = duel({k: v for k, v in candidats.items() if "boosting" not in k}, Xtr, ytr, cv=logo, scoring="average_precision", groups=train["year"])
res_ll = duel({k: v for k, v in candidats.items() if "boosting" not in k}, Xtr, ytr, cv=logo, scoring="neg_log_loss", groups=train["year"])
gb = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=150, categorical_features="from_dtype", random_state=0)
res_pr.loc["gradient boosting, profil + historique"] = duel({"gb": gb}, Xtr_gb, ytr, cv=logo, scoring="average_precision", groups=train["year"]).iloc[0]
res_ll.loc["gradient boosting, profil + historique"] = duel({"gb": gb}, Xtr_gb, ytr, cv=logo, scoring="neg_log_loss", groups=train["year"]).iloc[0]
print("Aire précision-rappel, une édition laissée de côté à la fois"); print(res_pr.sort_values("mean", ascending=False).round(3))
print("Perte logarithmique (négatif, plus haut = mieux)"); print(res_ll.sort_values("mean", ascending=False).round(3))

# %% [markdown]
# ## Verdict sur 2024 (une seule fois)

# %%
gagnant = res_ll["mean"].idxmax()
print("choix (perte logarithmique) :", gagnant)
Xte = test[profil + histo]
if "boosting" in gagnant:
    m = gb.fit(Xtr_gb, ytr); p = m.predict_proba(Xte.assign(pays=pd.Categorical(Xte["pays"], categories=Xtr_gb["pays"].cat.categories)))[:, 1]
else:
    m = candidats[gagnant].fit(Xtr, ytr); p = m.predict_proba(Xte)[:, 1]
b = DummyClassifier(strategy="prior").fit(Xtr, ytr).predict_proba(Xte)[:, 1]
yt = test["abandon"]
print(f"2024 | {gagnant} : PR-AUC {average_precision_score(yt, p):.3f}, perte log {log_loss(yt, p):.3f}")
print(f"2024 | taux moyen : PR-AUC {average_precision_score(yt, b):.3f}, perte log {log_loss(yt, b):.3f}")
print(f"taux d'abandon réel en 2024 : {yt.mean():.1%} ; prédit en moyenne : {p.mean():.1%}")
rate = train.groupby("premier_depart").abandon.mean().round(3).to_dict()
print("taux d'abandon à l'apprentissage, premier départ (1) ou non (0) :", rate)
