# %% [markdown]
# # Projet 4 : familles de morceaux de musique (corrigé)

# %%
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from parcours.datasets.musique import FEATURES, load_tracks

d = load_tracks()
print(d.shape)
d[FEATURES].describe().T[["mean", "std", "min", "max"]].round(2)

# %% [markdown]
# Les échelles sont très différentes (`duration_ms` en centaines de milliers, `valence` entre 0 et 1) : sans standardisation, la durée écraserait tout.
# On travaille sur un échantillon de 8 000 morceaux (le hiérarchique est lent).

# %%
s = d.sample(8000, random_state=0).reset_index(drop=True)
Z = StandardScaler().fit_transform(s[FEATURES])
pca = PCA().fit(Z)
cum = pca.explained_variance_ratio_.cumsum()
print("composantes pour 80 % de la variance :", int(np.argmax(cum >= 0.8)) + 1)
print(pd.DataFrame(pca.components_[:2].T, index=FEATURES, columns=["PC1", "PC2"]).round(2))

# %% [markdown]
# ## Duel : k-means contre hiérarchique, k de 2 à 12

# %%
rng = np.random.RandomState(0)
sub = rng.choice(len(Z), 3000, replace=False)  # silhouette sur 3 000 points (coût quadratique)
rows = []
for k in range(2, 13):
    km = KMeans(k, n_init=5, random_state=0).fit(Z)
    km2 = KMeans(k, n_init=5, random_state=1).fit(Z)
    hc = AgglomerativeClustering(k, linkage="ward").fit(Z)
    rows.append({
        "k": k,
        "silhouette k-means": silhouette_score(Z[sub], km.labels_[sub]),
        "silhouette hiérarchique": silhouette_score(Z[sub], hc.labels_[sub]),
        "stabilité k-means (ARI, 2 graines)": adjusted_rand_score(km.labels_, km2.labels_),
        "accord k-means / hiérarchique (ARI)": adjusted_rand_score(km.labels_, hc.labels_),
    })
res = pd.DataFrame(rows).set_index("k").round(3)
res

# %% [markdown]
# Aucun score ne désigne un gagnant net. k = 2 a la meilleure silhouette, mais deux familles (calme contre énergique) ne sont pas très utiles.
# Surtout, la **stabilité** change beaucoup d'un k à l'autre : avec k = 4 ou 6, deux graines différentes donnent des familles assez différentes (ARI autour de 0,6) ;
# avec k = 5 ou 7, on retrouve presque les mêmes. On choisit **k = 7** : stable, silhouette parmi les meilleures au-delà de k = 2, et assez de familles pour être nommées.
# Le hiérarchique est moins bon sur la silhouette et son accord avec k-means reste moyen : on garde k-means.

# %%
K = 7
km = KMeans(K, n_init=10, random_state=0).fit(Z)
s["famille"] = km.labels_
profil = s.groupby("famille")[FEATURES].mean().round(2)
profil["taille"] = s.groupby("famille").size()
profil

# %% [markdown]
# ## Vérification externe avec les genres (non utilisés pour apprendre)

# %%
print("information mutuelle ajustée familles / genres : %.2f" % adjusted_mutual_info_score(s.track_genre, s.famille))
top = (s.groupby("famille").track_genre.agg(lambda g: ", ".join(g.value_counts().head(4).index)))
top
