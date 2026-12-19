# %% [markdown]
# # Projet 0 : explorer le Pokédex (corrigé)

# %%
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from parcours.datasets.pokedex import load_pokedex

d = load_pokedex()
print(d.shape)
print(d.dtypes)
d.head()

# %% [markdown]
# ## Valeurs manquantes
# `type2` est vide quand le Pokémon n'a qu'un seul type : ce n'est pas une erreur, c'est une information.

# %%
print(d.isna().sum())
print(f"{d.type2.isna().mean():.0%} des Pokémon n'ont qu'un type")

# %% [markdown]
# ## Questions

# %%
stats = ["hp", "attack", "defense", "sp_atk", "sp_def", "speed"]
par_type = d.groupby("type1")[stats].agg(["mean", "std", "count"])
print("Meilleure attaque moyenne :", d.groupby("type1").attack.mean().idxmax())
print("Pire vitesse moyenne :", d.groupby("type1").speed.mean().idxmin())
print(d.nlargest(5, "speed")[["name", "speed"]])
d["resistance"] = d.hp + d.defense
print(d.nlargest(5, "resistance")[["name", "resistance"]])
print(d.groupby("generation")[stats].mean().round(1))

# %% [markdown]
# ## Quatre graphiques

# %%
fig, ax = plt.subplots(2, 2, figsize=(12, 9))
ax[0, 0].hist(d.speed, bins=25)
ax[0, 0].set(title="Distribution de la vitesse", xlabel="vitesse", ylabel="nombre de Pokémon")
m = d.groupby("type1").attack.mean().sort_values()
ax[0, 1].barh(m.index, m.values)
ax[0, 1].set(title="Attaque moyenne par type", xlabel="attaque moyenne")
ax[1, 0].scatter(d.attack, d.defense, s=8, alpha=0.5)
ax[1, 0].set(title="Attaque contre défense", xlabel="attaque", ylabel="défense")
d.boxplot(column="attack", by="generation", ax=ax[1, 1])
ax[1, 1].set(title="Attaque par génération", xlabel="génération", ylabel="attaque")
plt.suptitle("")
plt.tight_layout()
fig.savefig("pokedex.png", dpi=100)

# %% [markdown]
# ## Conclusion
# Les types ont des profils différents (les Dragon attaquent fort, les Insecte sont plus faibles), mais les écarts-types sont grands :
# une stat seule ne suffit pas à deviner un type. Ce sera le sujet du projet 6, avec du texte.
