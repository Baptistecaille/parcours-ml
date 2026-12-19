"""Projet 0 : le Pokédex (statistiques de base)."""
from __future__ import annotations

import pandas as pd

from parcours.data import data_dir, fetch

URL = "https://raw.githubusercontent.com/lgreski/pokemonData/master/Pokemon.csv"


def load_pokedex() -> pd.DataFrame:
    """Un Pokémon par ligne (formes de base seulement).

    Colonnes : id, name, type1, type2 (NaN si absent), hp, attack, defense, sp_atk, sp_def, speed, generation.
    """
    raw = pd.read_csv(fetch(URL, data_dir() / "pokedex.csv"))
    raw = raw[raw["Form"].fillna(" ").str.strip() == ""]
    d = raw.rename(columns={
        "ID": "id", "Name": "name", "Type1": "type1", "Type2": "type2", "HP": "hp", "Attack": "attack",
        "Defense": "defense", "Sp. Atk": "sp_atk", "Sp. Def": "sp_def", "Speed": "speed", "Generation": "generation",
    })
    d["type2"] = d["type2"].replace(r"^\s*$", pd.NA, regex=True)
    cols = ["id", "name", "type1", "type2", "hp", "attack", "defense", "sp_atk", "sp_def", "speed", "generation"]
    return d[cols].drop_duplicates("id").drop_duplicates("name").reset_index(drop=True)
