"""Projet 1 : valeur marchande des joueurs de foot (FIFA 23)."""
from __future__ import annotations

import pandas as pd
import pyarrow.parquet as pq

from parcours.data import data_dir, fetch

URL = ("https://huggingface.co/datasets/open-data-benchmarks/fifa-football-players-attributes-dataset"
       "/resolve/main/data/male_players.parquet")
FIFA_VERSION = "23"
NUMERIC = ["overall", "potential", "value_eur", "wage_eur", "age", "height_cm", "weight_kg", "league_level",
           "club_contract_valid_until_year", "weak_foot", "skill_moves", "international_reputation",
           "pace", "shooting", "passing", "dribbling", "defending", "physic"]
RAW = ["player_id", "fifa_update", "player_positions", "preferred_foot"] + NUMERIC
GROUPS = {"GK": "GK", "CB": "DEF", "LB": "DEF", "RB": "DEF", "LWB": "DEF", "RWB": "DEF", "CDM": "MID", "CM": "MID",
          "CAM": "MID", "LM": "MID", "RM": "MID"}
WAGE = "wage_eur"  # quasi simultané à la valeur : à discuter avant de le garder


def _reduced() -> pd.DataFrame:
    cache = data_dir() / "fifa23_joueurs.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    big = fetch(URL, data_dir() / "fifa_male_players.parquet")
    f = pq.ParquetFile(big)
    parts = []
    for g in range(f.num_row_groups):
        t = f.read_row_group(g, columns=RAW + ["fifa_version"]).to_pandas()
        parts.append(t[t.fifa_version == FIFA_VERSION].drop(columns="fifa_version"))
    d = pd.concat(parts)
    d["fifa_update"] = pd.to_numeric(d["fifa_update"])
    d = d.sort_values("fifa_update").groupby("player_id").tail(1)  # une ligne par joueur
    for c in NUMERIC:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d.reset_index(drop=True).to_parquet(cache)
    return d.reset_index(drop=True)


def load_players() -> tuple[pd.DataFrame, pd.Series]:
    """Retourne (X, y) : une ligne par joueur, y = valeur marchande en euros.

    X est numérique (valeurs manquantes conservées : poste de gardien sans `pace`, etc.).
    `release_clause_eur` est exclue (calculée à partir de la valeur : fuite pure).
    `wage_eur` est gardée : à toi de décider, voir l'énoncé.
    """
    d = _reduced()
    d = d[d["value_eur"] > 0].reset_index(drop=True)
    main = d["player_positions"].str.split(",").str[0].str.strip().map(GROUPS).fillna("ATT")
    X = d.drop(columns=["player_id", "fifa_update", "player_positions", "preferred_foot", "value_eur"])
    X["pied_droit"] = (d["preferred_foot"] == "Right").astype(int)
    X = pd.concat([X, pd.get_dummies(main, prefix="poste").astype(int)], axis=1)
    return X, d["value_eur"].rename("value_eur")
