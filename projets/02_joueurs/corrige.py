# %% [markdown]
# # Projet 2 : valeur d'un joueur de foot (corrigé)

# %%
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge, LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from parcours.datasets.joueurs import WAGE, load_players
from parcours.duel import duel

X, y = load_players()
ylog = np.log1p(y)
print(X.shape, "| valeur médiane : %.0f €, max : %.0f €" % (y.median(), y.max()))

# %% [markdown]
# ## La cible
# La valeur s'étale sur plusieurs ordres de grandeur : on prédit son **logarithme**, et la métrique est l'erreur quadratique moyenne (RMSE) sur ce log,
# c'est-à-dire une erreur relative (0,3 ≈ se tromper d'environ 35 %).

# %%
Xtr, Xte, ytr, yte = train_test_split(X, ylog, test_size=0.2, random_state=0)  # une ligne par joueur : pas de fuite entre ensembles
print(len(Xtr), "pour apprendre,", len(Xte), "pour le test (on n'y touche plus)")

# %% [markdown]
# ## Fuite : le salaire

# %%
print("Corrélation avec log(valeur) :")
print("  log(salaire)  %.2f" % np.corrcoef(ylog, np.log1p(X[WAGE].fillna(0)))[0, 1])
print("  note globale  %.2f" % np.corrcoef(ylog, X["overall"])[0, 1])
print("  âge           %.2f" % np.corrcoef(ylog, X["age"])[0, 1])

# %% [markdown]
# ## Le duel

# %%
def candidats():
    prep = lambda: [SimpleImputer(strategy="median"), StandardScaler()]
    return {
        "base (moyenne)": DummyRegressor(),
        "régression linéaire": make_pipeline(*prep(), LinearRegression()),
        "Ridge": make_pipeline(*prep(), Ridge(alpha=10)),
        "forêt aléatoire": make_pipeline(SimpleImputer(strategy="median"), RandomForestRegressor(150, min_samples_leaf=3, n_jobs=-1, random_state=0)),
        "gradient boosting": HistGradientBoostingRegressor(random_state=0),
    }

SCORING = "neg_root_mean_squared_error"
avec = duel(candidats(), Xtr, ytr, cv=5, scoring=SCORING)
sans = duel(candidats(), Xtr.drop(columns=[WAGE]), ytr, cv=5, scoring=SCORING)
print("AVEC le salaire (score = -RMSE, plus haut = mieux)"); print(avec.round(3))
print("SANS le salaire"); print(sans.round(3))

# %% [markdown]
# Surprise : le salaire n'apporte **presque rien** (les deux tableaux sont quasi identiques). Les modèles retrouvent déjà la valeur à partir de la note
# globale, du potentiel et de l'âge. La raison : dans le jeu FIFA, la valeur est calculée par une formule à partir de ces quantités. Le problème est donc
# plus facile que dans la vraie vie, et ce n'est pas une qualité du modèle. On garde la version **sans salaire**, qui est la seule utilisable pour un joueur
# dont on ignore le contrat.
#
# Pour un duel plus parlant, on retire aussi `overall` et `potential` (des notes qui résument déjà tout) et on repart des seules caractéristiques brutes :

# %%
brut = Xtr.drop(columns=[WAGE, "overall", "potential"])
sans_notes = duel(candidats(), brut, ytr, cv=5, scoring=SCORING)
print("SANS salaire ni notes globales"); print(sans_notes.round(3))

# %% [markdown]
# ## Surapprentissage

# %%
rows = []
for depth in [2, 4, 8, 16, None]:
    m = make_pipeline(SimpleImputer(strategy="median"), RandomForestRegressor(60, max_depth=depth, n_jobs=-1, random_state=0))
    Xa = Xtr.drop(columns=[WAGE])
    m.fit(Xa, ytr)
    rows.append({"profondeur": depth, "RMSE apprentissage": mean_squared_error(ytr, m.predict(Xa)) ** .5})
    from sklearn.model_selection import cross_val_score
    rows[-1]["RMSE validation"] = -cross_val_score(m, Xa, ytr, cv=3, scoring=SCORING).mean()
print(pd.DataFrame(rows).round(3))

# %% [markdown]
# ## Verdict : une seule évaluation sur le test

# %%
def verdict(table, Xtr_, Xte_):
    gagnant = table.index[0]
    modele = candidats()[gagnant].fit(Xtr_, ytr)
    rmse = mean_squared_error(yte, modele.predict(Xte_)) ** .5
    base = mean_squared_error(yte, DummyRegressor().fit(Xtr_, ytr).predict(Xte_)) ** .5
    ecart = table["mean"].iloc[0] - table["mean"].iloc[1]
    egalite = ecart < table["std"].iloc[:2].max()
    print(f"Gagnant : {gagnant} | RMSE test {rmse:.3f} contre {base:.3f} pour la moyenne")
    print(f"Écart avec le second : {ecart:.3f} pour un écart-type de {table['std'].iloc[0]:.3f} -> " + ("égalité statistique : on départage sur le temps de calcul" if egalite else "écart net"))

print("--- avec les notes globales (sans salaire)")
verdict(sans, Xtr.drop(columns=[WAGE]), Xte.drop(columns=[WAGE]))
print("--- sans salaire ni notes globales")
verdict(sans_notes, brut, Xte.drop(columns=[WAGE, "overall", "potential"]))
