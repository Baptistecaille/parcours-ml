# %% [markdown]
# # Projet 7 : affluence de vélos en libre-service (corrigé)
# Données : Capital Bikeshare, Washington, 2011-2012 (Fanaee-T et Gama, UCI).

# %%
import numpy as np
import pandas as pd
import torch
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import TimeSeriesSplit

from parcours.datasets.velos import CALENDAR, WEATHER, add_lags, load_bikes, time_split
from parcours.duel import duel

d = load_bikes()
print(d.shape, "| heures manquantes :", int(d.cnt.isna().sum()))
print("moyenne par heure du jour :", d.groupby("hour").cnt.mean().round(0).astype(int).to_dict())

# %% [markdown]
# Les 165 heures manquantes sont de petits trous isolés : pour le tableau de variables, on laisse `NaN` (le gradient boosting sait les gérer) et on
# supprime ces heures comme cibles. Pour le réseau récurrent, qui a besoin d'une suite complète, on interpole.
#
# ## Découpage dans le temps et variables de retard

# %%
LAGS = ("lag_24", "lag_48", "lag_168")
data = add_lags(d)
train, test = time_split(data)
train, test = train.dropna(subset=["cnt"]), test.dropna(subset=["cnt"])
feats = CALENDAR + WEATHER + list(LAGS)
print("apprentissage jusqu'au", train.index.max(), "| test à partir du", test.index.min(), "|", len(test), "heures")

# %% [markdown]
# ## Les modèles de base : hier et la semaine dernière

# %%
class MemeHeure(BaseEstimator, RegressorMixin):
    """Prévoit l'affluence par celle d'il y a 24 h ou 168 h (valeur absente : médiane de l'apprentissage)."""
    def __init__(self, col="lag_24"): self.col = col
    def fit(self, X, y): self.mediane_ = float(np.median(y)); return self
    def predict(self, X): return X[self.col].fillna(self.mediane_).to_numpy()

candidats = {
    "même heure hier": MemeHeure("lag_24"),
    "même heure la semaine dernière": MemeHeure("lag_168"),
    "gradient boosting": HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=0),
}
Xtr, ytr = train[feats], train["cnt"]
tscv = TimeSeriesSplit(n_splits=4)
res = duel(candidats, Xtr, ytr, cv=tscv, scoring="neg_root_mean_squared_error")
print("RMSE moyen sur 4 fenêtres croissantes (score = -RMSE)"); print(res.round(1))

# %% [markdown]
# ## Un petit réseau récurrent (GRU)
# Il lit les 168 heures qui se terminent 24 h avant l'heure à prévoir, et reçoit en plus le calendrier et la météo de l'heure à prévoir.
# Comme un entraînement est plus long, on le compare à un seul bloc de validation (septembre-octobre 2012), appris sur ce qui précède.

# %%
torch.manual_seed(0)
serie = d["cnt"].interpolate(limit_direction="both")
scale = serie.max()
W = 168
def tenseurs(index):
    seq, ctx, y = [], [], []
    pos = {t: i for i, t in enumerate(d.index)}
    for t in index:
        i = pos[t] - 24
        if i - W + 1 < 0: continue
        seq.append(serie.iloc[i - W + 1: i + 1].to_numpy() / scale)
        h = d.at[t, "hour"]
        ctx.append([np.sin(2 * np.pi * h / 24), np.cos(2 * np.pi * h / 24), d.at[t, "weekday"] / 6, d.at[t, "workingday"], d.at[t, "holiday"],
                    d.at[t, "temp"], d.at[t, "hum"], d.at[t, "windspeed"], d.at[t, "weathersit"] / 4])
        y.append(d.at[t, "cnt"] / scale)
    f = lambda a: torch.tensor(np.array(a), dtype=torch.float32)
    return f(seq).unsqueeze(-1), f(ctx), f(y)

class Reseau(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.gru = torch.nn.GRU(1, 32, batch_first=True)
        self.tete = torch.nn.Sequential(torch.nn.Linear(32 + 9, 64), torch.nn.ReLU(), torch.nn.Linear(64, 1))
    def forward(self, seq, ctx):
        _, h = self.gru(seq)
        return self.tete(torch.cat([h[-1], ctx], 1)).squeeze(-1)

def entrainer(idx_train, epochs=12):
    S, C, Y = tenseurs(idx_train)
    net, opt = Reseau(), None
    opt = torch.optim.Adam(net.parameters(), 3e-3)
    for _ in range(epochs):
        perm = torch.randperm(len(Y))
        for b in perm.split(128):
            opt.zero_grad()
            torch.nn.functional.mse_loss(net(S[b], C[b]), Y[b]).backward()
            opt.step()
    return net

def predire(net, idx):
    S, C, Y = tenseurs(idx)
    with torch.no_grad():
        return (net(S, C) * scale).numpy(), (Y * scale).numpy()

# %%
coupe = pd.Timestamp("2012-09-01")
a = train[train.index < coupe]
v = train[(train.index >= coupe)]
net = entrainer(a.index)
p_gru, y_val = predire(net, v.index)
hgb = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=0).fit(a[feats], a["cnt"])
rmse = lambda y, p: mean_squared_error(y, p) ** .5
bloc = pd.DataFrame({
    "même heure hier": [rmse(v["cnt"], v["lag_24"].fillna(a["cnt"].median()))],
    "même heure la semaine dernière": [rmse(v["cnt"], v["lag_168"].fillna(a["cnt"].median()))],
    "gradient boosting": [rmse(v["cnt"], hgb.predict(v[feats]))],
    "GRU": [rmse(y_val, p_gru)],
}, index=["RMSE sur sept.-oct. 2012"]).T.sort_values("RMSE sur sept.-oct. 2012")
print(bloc.round(1))

# %% [markdown]
# Le gradient boosting (73,6) et le réseau récurrent (73,8) sont à égalité sur le bloc de validation : le GRU n'apporte rien ici et demande beaucoup plus de calcul. On garde le gradient boosting. Les deux battent nettement « même heure la semaine dernière » (114).

# %% [markdown]
# ## Verdict sur le test (novembre-décembre 2012), une seule fois

# %%
gagnant = bloc.index[0]
print("modèle choisi :", gagnant)
if gagnant == "GRU":
    net = entrainer(train.index)
    p, y_t = predire(net, test.index)
else:
    final = {"gradient boosting": candidats["gradient boosting"]}.get(gagnant)
    if final is not None:
        final.fit(Xtr, ytr); p = final.predict(test[feats])
    else:
        col = "lag_24" if "hier" in gagnant else "lag_168"
        p = test[col].fillna(ytr.median()).to_numpy()
    y_t = test["cnt"].to_numpy()
base = test["lag_168"].fillna(ytr.median()).to_numpy()
print("RMSE test : %.1f | MAE : %.1f | même heure la semaine dernière : %.1f" % (rmse(y_t, p), mean_absolute_error(y_t, p), rmse(test["cnt"], base)))
err = pd.DataFrame({"heure": test["hour"].to_numpy(), "erreur": np.abs(np.asarray(y_t) - np.asarray(p))}).groupby("heure").erreur.mean().round(1)
print("erreur absolue moyenne par heure :", err.to_dict())
