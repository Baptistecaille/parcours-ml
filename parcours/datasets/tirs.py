"""Projet 2 : un tir sera-t-il un but ? (StatsBomb Open Data)

Données : StatsBomb Open Data, https://github.com/statsbomb/open-data.
Toute publication doit citer StatsBomb comme source et utiliser leur logo.
"""
from __future__ import annotations

import http.client
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from parcours.data import USER_AGENT, data_dir

BASE = "https://raw.githubusercontent.com/statsbomb/open-data/master/data/"
# (competition_id, season_id) : Coupe du monde 2018, Coupe du monde 2022, Euro 2020
COMPETITIONS = [(43, 3), (43, 106), (55, 43)]
NON_FEATURES = ["match_id", "xg_statsbomb"]  # match_id sert à découper, xg_statsbomb est le modèle de StatsBomb (à comparer, pas à utiliser)
GOAL_X, GOAL_Y = 120.0, 40.0


def _get(url: str, tries: int = 4):
    """Télécharge du JSON ; réessaie en cas de coupure réseau."""
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.load(r)
        except (OSError, http.client.HTTPException):
            if attempt == tries - 1:
                raise
            time.sleep(2 ** attempt)


def _shots_of_match(match_id: int) -> list[dict]:
    rows = []
    for e in _get(f"{BASE}events/{match_id}.json"):
        if e["type"]["name"] != "Shot" or e["period"] == 5:  # période 5 : tirs au but, un autre problème
            continue
        s, (x, y) = e["shot"], e["location"]
        rows.append({
            "match_id": match_id, "x": x, "y": y, "minute": e["minute"], "period": e["period"],
            "type": s["type"]["name"], "body_part": s["body_part"]["name"], "technique": s["technique"]["name"],
            "play_pattern": e["play_pattern"]["name"], "first_time": bool(s.get("first_time", False)),
            "under_pressure": bool(e.get("under_pressure", False)),
            "xg_statsbomb": s.get("statsbomb_xg"), "but": int(s["outcome"]["name"] == "Goal"),
        })
    return rows


def _raw() -> pd.DataFrame:
    cache = data_dir() / "tirs_statsbomb.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    ids = [m["match_id"] for c, s in COMPETITIONS for m in _get(f"{BASE}matches/{c}/{s}.json")]
    with ThreadPoolExecutor(8) as pool:
        rows = [r for part in pool.map(_shots_of_match, ids) for r in part]
    d = pd.DataFrame(rows)
    d.to_parquet(cache)
    return d


def load_shots() -> tuple[pd.DataFrame, pd.Series]:
    """Retourne (X, y) : un tir par ligne, y = 1 si but (hors tirs au but de fin de match).

    Colonnes de X : distance et angle au but, position, minute, type de tir (penalty, coup franc...),
    partie du corps (pied, tête), pression, etc. (variables catégorielles transformées en 0/1).
    Les colonnes de NON_FEATURES (match_id, xg_statsbomb) sont à écarter de l'apprentissage.
    """
    d = _raw()
    dx, dy = GOAL_X - d["x"], d["y"] - GOAL_Y
    X = pd.DataFrame({
        "match_id": d["match_id"], "xg_statsbomb": d["xg_statsbomb"],
        "distance": np.hypot(dx, dy),
        # angle sous lequel on voit le but (poteaux à y=36 et y=44)
        "angle": np.abs(np.arctan2(44 - d["y"], dx) - np.arctan2(36 - d["y"], dx)),
        "minute": d["minute"], "seconde_periode": (d["period"] > 1).astype(int),
        "first_time": d["first_time"].astype(int), "under_pressure": d["under_pressure"].astype(int),
    })
    cats = pd.get_dummies(d[["type", "body_part", "play_pattern"]], dtype=int)
    X = pd.concat([X, cats], axis=1)
    return X, d["but"].rename("but")
