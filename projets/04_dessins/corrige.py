# %% [markdown]
# # Projet 4 : reconnaître des dessins faits à la main (corrigé)
# Données : Quick, Draw ! (Google, CC-BY-4.0).

# %%
import time

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split

from parcours.datasets.dessins import load_drawings
from parcours.reseau_numpy import MLP, softmax_cross_entropy

X, y, noms = load_drawings(per_class=5000)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.1, random_state=0, stratify=y)
Xtr, Xva, ytr, yva = train_test_split(Xtr, ytr, test_size=0.111, random_state=0, stratify=ytr)
print(X.shape, "| apprentissage", len(ytr), "| validation", len(yva), "| test", len(yte), "| hasard :", f"{1/len(noms):.0%}")

# %% [markdown]
# ## Modèles classiques

# %%
resultats = []
def classique(nom, modele):
    t = time.time(); modele.fit(Xtr, ytr)
    resultats.append({"modèle": nom, "précision (validation)": (modele.predict(Xva) == yva).mean(), "secondes": time.time() - t})
classique("régression logistique (pixels)", LogisticRegression(max_iter=100))
classique("forêt aléatoire (100 arbres)", RandomForestClassifier(100, n_jobs=-1, random_state=0))
pd.DataFrame(resultats).round(3)

# %% [markdown]
# ## Réseau de neurones codé en NumPy (784 → 128 → 64 → 10)
# On suit la perte et la précision à chaque époque.

# %%
def entrainer_numpy(lr, epochs=15, batch=128, seed=0, verbose=True):
    net = MLP([784, 128, 64, len(noms)], seed=seed)
    rng = np.random.RandomState(seed)
    hist = []
    for ep in range(epochs):
        perm = rng.permutation(len(ytr))
        for i in range(0, len(perm), batch):
            b = perm[i:i + batch]
            loss, g = softmax_cross_entropy(net.forward(Xtr[b]), ytr[b])
            net.backward(g)
            net.step(lr)
        va = (net.predict(Xva) == yva).mean()
        hist.append(va)
        if verbose and (ep % 3 == 2 or ep == epochs - 1):
            print(f"époque {ep + 1:2d} | perte {loss:.3f} | précision validation {va:.3f}")
    return net, hist

t = time.time(); net_np, _ = entrainer_numpy(lr=0.01); t_np = time.time() - t

# %% [markdown]
# ### Effet du pas d'apprentissage (learning rate)

# %%
for lr in [0.0001, 0.01, 1.0]:
    _, h = entrainer_numpy(lr, epochs=5, verbose=False)
    print(f"lr = {lr:<7} -> précision validation après 5 époques : {h[-1]:.3f}")

# %% [markdown]
# Trop petit : le réseau apprend à peine ; correct : il converge ; trop grand : l'apprentissage diverge (la précision retombe vers le hasard).
#
# ## Le même réseau avec PyTorch

# %%
torch.manual_seed(0)
Xt, yt_ = torch.tensor(Xtr), torch.tensor(ytr, dtype=torch.long)
net_t = torch.nn.Sequential(torch.nn.Linear(784, 128), torch.nn.ReLU(), torch.nn.Linear(128, 64), torch.nn.ReLU(), torch.nn.Linear(64, len(noms)))
opt = torch.optim.SGD(net_t.parameters(), lr=0.01, momentum=0.9)
t = time.time()
for ep in range(15):
    perm = torch.randperm(len(yt_))
    for b in perm.split(128):
        opt.zero_grad()
        torch.nn.functional.cross_entropy(net_t(Xt[b]), yt_[b]).backward()
        opt.step()
t_t = time.time() - t
with torch.no_grad():
    acc_t = (net_t(torch.tensor(Xva)).argmax(1).numpy() == yva).mean()

# %% [markdown]
# ## Le duel

# %%
n_param = sum(w.size for w in net_np.W) + sum(b.size for b in net_np.b)
resultats += [
    {"modèle": "réseau NumPy", "précision (validation)": (net_np.predict(Xva) == yva).mean(), "secondes": t_np},
    {"modèle": "réseau PyTorch", "précision (validation)": acc_t, "secondes": t_t},
]
duel = pd.DataFrame(resultats).sort_values("précision (validation)", ascending=False).round(3)
print(f"paramètres des réseaux : {n_param}")
duel

# %% [markdown]
# Dans cette exécution, le réseau PyTorch (0,848) et le réseau NumPy (0,839) sont à égalité : sur environ 5 000 images de validation, l'écart-type d'une précision est d'environ 0,5 point, et c'est la même architecture avec le même algorithme. PyTorch est simplement plus rapide. Les deux dépassent la forêt aléatoire (0,819) de 2 à 3 points, au prix de réglages (pas d'apprentissage, nombre d'époques). Un seul entraînement par modèle : répéter avec plusieurs graines avant de conclure.

# %% [markdown]
# ## Verdict sur le test et erreurs

# %%
gagnant = duel.iloc[0]["modèle"]
print("choix :", gagnant)
pred = {"réseau NumPy": lambda: net_np.predict(Xte),
        "réseau PyTorch": lambda: net_t(torch.tensor(Xte)).argmax(1).detach().numpy()}.get(gagnant)
if pred is not None:
    p = pred()
    print(f"précision test : {(p == yte).mean():.3f}")
    cm = confusion_matrix(yte, p)
    off = [(cm[i, j], noms[i], noms[j]) for i in range(len(noms)) for j in range(len(noms)) if i != j]
    print("confusions les plus fréquentes (nombre, vrai, prédit) :", sorted(off, reverse=True)[:4])
