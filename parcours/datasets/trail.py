"""Projet 8 : résultats de l'UTMB, 2003-2024 (Hugging Face, pablosastregarau/utmb_results_archives, licence MIT).

Attention : les abandons ne sont enregistrés qu'à partir de 2017. Avant, seuls les arrivants figurent dans les résultats.
"""
from __future__ import annotations

import pandas as pd

from parcours.data import data_dir, fetch

BASE = "https://huggingface.co/datasets/pablosastregarau/utmb_results_archives/resolve/main/"
YEARS = list(range(2003, 2020)) + [2021, 2022, 2023, 2024]  # pas d'édition en 2020
FIRST_YEAR_WITH_DNF = 2017


def load_utmb() -> pd.DataFrame:
    """Une ligne par coureur et par édition.

    Colonnes : runner (identifiant stable d'un coureur), year, gender (H/F), age_group, country, finished (0/1), seconds (NaN si abandon).
    Les années avant 2017 n'ont que des arrivants : pour étudier l'abandon, filtre sur `year >= FIRST_YEAR_WITH_DNF`.
    """
    parts = []
    for y in YEARS:
        d = pd.read_csv(fetch(BASE + f"utmb_results_{y}.csv", data_dir() / f"utmb/utmb_results_{y}.csv"))
        d["year"] = y
        parts.append(d)
    a = pd.concat(parts, ignore_index=True)
    t = a["time"].str.split(":", expand=True).astype(float)
    out = pd.DataFrame({
        "runner": a["runnerUri"], "year": a["year"], "gender": a["gender"], "age_group": a["ageGroup"],
        "country": a["nationalityCode"], "finished": a["time"].notna().astype(int),
        "seconds": t[0] * 3600 + t[1] * 60 + t[2],
    })
    return out.dropna(subset=["runner"]).reset_index(drop=True)


def add_history(d: pd.DataFrame) -> pd.DataFrame:
    """Ajoute, pour chaque ligne, ce que l'on savait du coureur AVANT cette édition (éditions strictement antérieures).

    Colonnes : prev_starts, prev_finishes, prev_finish_rate (NaN pour un premier départ), prev_best_seconds (NaN sans arrivée antérieure).
    """
    d = d.sort_values(["runner", "year"]).copy()
    g = d.groupby("runner")
    d["prev_starts"] = g.cumcount()
    d["prev_finishes"] = g["finished"].cumsum() - d["finished"]
    d["prev_finish_rate"] = d["prev_finishes"] / d["prev_starts"].where(d["prev_starts"] > 0)
    best = g["seconds"].transform(lambda s: s.shift().cummin())
    d["prev_best_seconds"] = best
    return d.sort_index()
