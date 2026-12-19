# %% [markdown]
# # Projet 1 : coder ses propres modèles (corrigé)
# Le code des fonctions et des classes est dans `corrige_modeles.py`. Ce carnet s'en sert sur le Pokédex :
# prévoir les points de vie (`hp`) d'un Pokémon à partir de ses cinq autres statistiques.

# %%
import numpy as np
from parcours.datasets.pokedex import load_pokedex
from corrige_modeles import (
    Modele, ModeleMoyenne, KPlusProchesVoisins, RegressionLineaire,
    KPlusProchesVoisinsSklearn, decouper, mini_duel, rmse, mae,
)

d = load_pokedex()
variables = ["attack", "defense", "sp_atk", "sp_def", "speed"]
X, y = d[variables].to_numpy(float), d["hp"].to_numpy(float)
X_app, X_test, y_app, y_test = decouper(X, y, part_test=0.2, graine=0)
print(X_app.shape, X_test.shape)

# %% [markdown]
# ## La classe abstraite fait respecter le contrat

# %%
try:
    Modele()
except TypeError as erreur:
    print("Modele() refusé :", erreur)

class SansPredict(Modele):
    def fit(self, X, y):
        return self

try:
    SansPredict()
except TypeError as erreur:
    print("SansPredict() refusé :", erreur)

# %% [markdown]
# ## Le duel à la main
# Les plus proches voisins utilisent des distances : sans mise à l'échelle, une stat à grande amplitude pèserait plus
# que les autres. Ici les cinq stats ont des échelles proches, on peut s'en passer pour une première version.

# %%
candidats = {
    "moyenne (base)": ModeleMoyenne(),
    "lineaire": RegressionLineaire(),
    "voisins k=5": KPlusProchesVoisins(k=5),
    "voisins k=25": KPlusProchesVoisins(k=25),
}
for nom, moyenne, ecart in mini_duel(candidats, X_app, y_app, k=5):
    print(f"{nom:15s} RMSE {moyenne:6.2f} ± {ecart:.2f}")

# %% [markdown]
# ## Comparer avec scikit-learn
# Notre classe compatible scikit-learn entre dans `parcours.duel.duel` comme n'importe quel modèle de la bibliothèque.
# Les découpages ne sont pas les mêmes que ceux de `mini_duel`, donc les chiffres diffèrent un peu.
# Nos voisins et ceux de scikit-learn donnent presque le même score : la petite différence vient des égalités
# de distance, que les deux codes ne départagent pas de la même façon.

# %%
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from parcours.duel import duel

print(duel(
    {
        "nos voisins k=25": KPlusProchesVoisinsSklearn(k=25),
        "sklearn voisins k=25": KNeighborsRegressor(n_neighbors=25),
        "sklearn lineaire": LinearRegression(),
    },
    X_app, y_app, cv=5, scoring="neg_root_mean_squared_error",
))

# %% [markdown]
# ## Verdict sur le test, une seule fois
# Les voisins arrivent premiers, mais l'écart avec la régression linéaire est plus petit qu'un écart-type :
# c'est une égalité. On garde le plus simple et le plus lisible, la régression linéaire (ses coefficients
# disent quelle stat compte). Elle bat nettement le modèle de base, qui ne regarde aucune stat.

# %%
gagnant = RegressionLineaire().fit(X_app, y_app)
predictions = gagnant.predict(X_test)
print(gagnant, "coefficients :", np.round(gagnant.coef_, 3))
print(f"Test : RMSE {rmse(y_test, predictions):.2f}, MAE {mae(y_test, predictions):.2f}")
print(f"Modèle de base sur le test : RMSE {rmse(y_test, ModeleMoyenne().fit(X_app, y_app).predict(X_test)):.2f}")

# %% [markdown]
# ## Ce qu'il faut retenir
# - Une **fonction** fait une chose et se teste seule (`rmse`, `decouper`, `plis`).
# - Une **classe** garde ses réglages (`k`) et ce qu'elle a appris (`moyenne_`, `coef_`) ensemble.
# - La **classe abstraite** `Modele` fixe le contrat : grâce à elle, `mini_duel` accepte n'importe quel modèle sans savoir lequel.
# - scikit-learn repose sur la même idée : c'est pour ça que `duel` peut comparer des modèles très différents.
