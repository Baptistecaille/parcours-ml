# %% [markdown]
# # Projet 5 : reconnaître la race de chats et de chiens (corrigé)
# Données : Oxford-IIIT Pets (Oxford VGG, CC-BY-SA-4.0).

# %%
import time
import warnings

import numpy as np
import pandas as pd
import timm
import torch
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

from parcours.datasets.animaux import augment, load_pets

warnings.filterwarnings("ignore")
torch.manual_seed(0)
Xtr, ytr, Xte, yte, noms = load_pets(size=224)
print(Xtr.shape, Xte.shape, len(noms), "races | hasard :", f"{1/len(noms):.1%}")
idx_a, idx_v = train_test_split(np.arange(len(ytr)), test_size=0.2, random_state=0, stratify=ytr)
resultats = []

def reduire(X, s):
    t = torch.from_numpy(X).permute(0, 3, 1, 2).float() / 255.0
    return torch.nn.functional.interpolate(t, size=(s, s), mode="area")

# %% [markdown]
# ## Base : régression logistique sur les pixels (32 × 32)

# %%
P = reduire(Xtr, 32).flatten(1).numpy()
t = time.time()
lr = make_pipeline(PCA(100, random_state=0), LogisticRegression(max_iter=300)).fit(P[idx_a], ytr[idx_a])
resultats.append({"modèle": "régression logistique sur pixels", "précision (validation)": lr.score(P[idx_v], ytr[idx_v]), "secondes": time.time() - t})
pd.DataFrame(resultats).round(3)

# %% [markdown]
# ## Petit réseau convolutif, de zéro (64 × 64), avec et sans augmentation

# %%
T64 = reduire(Xtr, 64)
mean, std = T64.mean((0, 2, 3), keepdim=True), T64.std((0, 2, 3), keepdim=True)
norm = lambda x: (x - mean) / std
Y = torch.tensor(ytr, dtype=torch.long)

def cnn():
    bloc = lambda a, b: torch.nn.Sequential(torch.nn.Conv2d(a, b, 3, padding=1), torch.nn.BatchNorm2d(b), torch.nn.ReLU(), torch.nn.MaxPool2d(2))
    return torch.nn.Sequential(bloc(3, 32), bloc(32, 64), bloc(64, 128), bloc(128, 128), torch.nn.AdaptiveAvgPool2d(1),
                               torch.nn.Flatten(), torch.nn.Dropout(0.3), torch.nn.Linear(128, len(noms)))

def entrainer(avec_augmentation, epochs=20):
    torch.manual_seed(0)
    g = torch.Generator().manual_seed(0)
    net = cnn()
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-3)
    hist = []
    t0 = time.time()
    for ep in range(epochs):
        net.train()
        perm = torch.from_numpy(np.random.RandomState(ep).permutation(idx_a))
        for b in perm.split(64):
            x = T64[b]
            if avec_augmentation:
                x = augment(x, g)  # seulement sur l'apprentissage
            opt.zero_grad()
            torch.nn.functional.cross_entropy(net(norm(x)), Y[b]).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            acc = lambda idx: (net(norm(T64[idx])).argmax(1) == Y[idx]).float().mean().item()
            hist.append((acc(torch.from_numpy(idx_a[:800])), acc(torch.from_numpy(idx_v))))
    return net, hist, time.time() - t0

res_cnn = {}
for aug in (False, True):
    net, hist, sec = entrainer(aug)
    res_cnn[aug] = (net, hist, sec)
    print(f"augmentation={aug} | apprentissage {hist[-1][0]:.3f} | validation {hist[-1][1]:.3f} | {sec:.0f} s")
    resultats.append({"modèle": f"petit CNN de zéro ({'avec' if aug else 'sans'} augmentation)", "précision (validation)": hist[-1][1], "secondes": sec})

# %% [markdown]
# Le petit réseau appris de zéro reste très faible (environ un quart de bonnes réponses sur 37 races) : 3 000 photos ne suffisent pas pour apprendre à voir. Dans les deux cas, la précision d'apprentissage dépasse nettement celle de validation (surapprentissage). L'augmentation gagne quelques points, mais sur un seul entraînement et 736 images de validation (écart-type d'environ 1,6 point), cet écart est à peine plus grand que le bruit : à confirmer en répétant avec d'autres graines.
#
# ## Transfert d'apprentissage : ResNet-18 pré-entraîné, utilisé tel quel

# %%
t = time.time()
backbone = timm.create_model("resnet18.a1_in1k", pretrained=True, num_classes=0).eval()
cfg = backbone.pretrained_cfg
m_, s_ = torch.tensor(cfg["mean"]).view(1, 3, 1, 1), torch.tensor(cfg["std"]).view(1, 3, 1, 1)

def caracteristiques(X, batch=64):
    out = []
    with torch.no_grad():
        for i in range(0, len(X), batch):
            x = torch.from_numpy(X[i:i + batch]).permute(0, 3, 1, 2).float() / 255.0
            out.append(backbone((x - m_) / s_))
    return torch.cat(out).numpy()

Ftr, Fte = caracteristiques(Xtr), caracteristiques(Xte)
t_feat = time.time() - t
t = time.time()
clf = LogisticRegression(max_iter=1000, C=1.0).fit(Ftr[idx_a], ytr[idx_a])
resultats.append({"modèle": "ResNet-18 pré-entraîné + régression logistique", "précision (validation)": clf.score(Ftr[idx_v], ytr[idx_v]),
                  "secondes": t_feat * len(idx_a) / (len(Xtr) + len(Xte)) + time.time() - t})
duel = pd.DataFrame(resultats).sort_values("précision (validation)", ascending=False).round(3)
duel

# %% [markdown]
# ## Verdict sur le test officiel et confusions

# %%
gagnant = duel.iloc[0]["modèle"]
print("choix :", gagnant)
clf = LogisticRegression(max_iter=1000).fit(Ftr, ytr)
p = clf.predict(Fte)
print(f"précision test : {(p == yte).mean():.3f}")
from sklearn.metrics import confusion_matrix
cm = confusion_matrix(yte, p)
off = sorted(((cm[i, j], noms[i], noms[j]) for i in range(len(noms)) for j in range(len(noms)) if i != j), reverse=True)[:4]
print("confusions les plus fréquentes (nombre, vrai, prédit) :", [(int(n), a, b) for n, a, b in off])
