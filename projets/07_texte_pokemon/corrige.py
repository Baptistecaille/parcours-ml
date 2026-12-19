# %% [markdown]
# # Projet 7 : deviner le type d'un Pokémon d'après sa description (corrigé)
# Descriptions : PokéAPI. Types : CSV du projet 0.

# %%
import os
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
import time
import warnings

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.decomposition import TruncatedSVD
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.pipeline import make_pipeline

from parcours.datasets.pokemon_texte import load_descriptions
from parcours.duel import baseline_score, duel

warnings.filterwarnings("ignore")
textes, types, groupes = load_descriptions()
textes, types, groupes = np.array(textes, dtype=object), np.array(types), np.array(groupes)
print(len(textes), "Pokémon,", len(set(types)), "types,", len(set(groupes)), "chaînes d'évolution")
print("précision de « toujours le type le plus fréquent » : %.1f%%" % (100 * baseline_score(types, "classification")))

# %% [markdown]
# ## Découpage par chaînes d'évolution

# %%
tr, te = next(GroupShuffleSplit(1, test_size=0.2, random_state=0).split(textes, types, groupes))
Ttr, Tte, ytr, yte, gtr = textes[tr], textes[te], types[tr], types[te], groupes[tr]
print(len(tr), "pour apprendre,", len(te), "pour tester ; chaînes en commun :", len(set(gtr) & set(groupes[te])))

# %% [markdown]
# ## Duel : trois façons de représenter le texte

# %%
cv = GroupKFold(5)
tfidf = lambda: TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, stop_words="english")
candidats_texte = {
    "base (type le plus fréquent)": make_pipeline(tfidf(), DummyClassifier()),
    "TF-IDF + logistique": make_pipeline(tfidf(), LogisticRegression(C=10, max_iter=2000)),
    "TF-IDF + SVD(100) + logistique": make_pipeline(tfidf(), TruncatedSVD(100, random_state=0), LogisticRegression(C=10, max_iter=2000)),
}
t = time.time()
modele_emb = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
E_all = modele_emb.encode(list(textes), batch_size=32, show_progress_bar=False)
t_emb = time.time() - t
print(f"plongements calculés en {t_emb:.0f} s ({E_all.shape[1]} dimensions)")
tab = []
for scoring in ("accuracy", "f1_macro"):
    a = duel(candidats_texte, Ttr, ytr, cv=cv, scoring=scoring, groups=gtr)
    b = duel({"MiniLM + logistique": LogisticRegression(C=10, max_iter=2000)}, E_all[tr], ytr, cv=cv, scoring=scoring, groups=gtr)
    tab.append(pd.concat([a, b]).sort_values("mean", ascending=False).round(3).add_prefix(scoring + " "))
for x in tab: print(x, "\n")

# %% [markdown]
# Sur le F1 macro, les trois représentations sont à égalité (0,31 à 0,32, avec des écarts-types de 0,03 à 0,05). Sur la précision, TF-IDF seul (0,439) et avec SVD (0,445) battent même le modèle pré-entraîné MiniLM (0,407), pourtant bien plus lourd (téléchargement, calcul). Avec environ 800 textes, le modèle simple suffit. Les mots qui pèsent le plus sont de vrais indices (flames, water, electricity) ; « tea » ou « said » pour les Fantômes sont des accidents du corpus.

# %% [markdown]
# ## Lire le modèle : les mots qui comptent

# %%
vec = tfidf().fit(Ttr)
lr = LogisticRegression(C=10, max_iter=2000).fit(vec.transform(Ttr), ytr)
mots = np.array(vec.get_feature_names_out())
for i, c in enumerate(lr.classes_):
    if c in ("Fire", "Water", "Grass", "Electric", "Ghost", "Rock"):
        print(f"{c:9s}", ", ".join(mots[np.argsort(lr.coef_[i])[-6:][::-1]]))

# %% [markdown]
# ## Verdict sur le test

# %%
gagnant = tab[0].index[0]
print("choix (précision) :", gagnant)
if "MiniLM" in gagnant:
    m = LogisticRegression(C=10, max_iter=2000).fit(E_all[tr], ytr); p = m.predict(E_all[te])
else:
    m = candidats_texte[gagnant].fit(Ttr, ytr); p = m.predict(Tte)
base = DummyClassifier().fit(Ttr, ytr).predict(Tte)
print(f"test | précision {accuracy_score(yte, p):.3f} (base : {accuracy_score(yte, base):.3f}) | F1 macro {f1_score(yte, p, average='macro'):.3f} (base : {f1_score(yte, base, average='macro'):.3f})")
