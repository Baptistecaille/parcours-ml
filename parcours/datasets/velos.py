"""Projet 8 : affluence de vélos en libre-service (Capital Bikeshare, Washington, 2011-2012).

Données : Fanaee-T & Gama (2013), UCI Machine Learning Repository, dataset 275. Ce sont des vélos de Washington, pas de Paris.
"""
from __future__ import annotations

import zipfile

import pandas as pd

from parcours.data import data_dir, fetch

URL = "https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip"
WEATHER = ["temp", "hum", "windspeed", "weathersit"]
CALENDAR = ["hour", "weekday", "workingday", "holiday", "month"]


def load_bikes() -> pd.DataFrame:
    """Série horaire complète, indexée par date et heure. `cnt` = locations dans l'heure (NaN : heure absente des données, 165 au total)."""
    z = zipfile.ZipFile(fetch(URL, data_dir() / "bike_sharing.zip"))
    d = pd.read_csv(z.open("hour.csv"))
    d.index = pd.to_datetime(d["dteday"]) + pd.to_timedelta(d["hr"], unit="h")
    d = d.rename(columns={"hr": "hour", "mnth": "month"})
    full = pd.date_range(d.index.min(), d.index.max(), freq="h")
    d = d.reindex(full)
    d["hour"], d["weekday"], d["month"] = full.hour, full.day_of_week, full.month
    for c in ["workingday", "holiday", *WEATHER]:
        d[c] = d[c].ffill()  # météo et calendrier : on reprend la valeur précédente pour les heures absentes
    return d[["cnt", *CALENDAR, *WEATHER]]


def add_lags(d: pd.DataFrame, lags=(24, 48, 168)) -> pd.DataFrame:
    """Ajoute `lag_<k>` = affluence il y a k heures. Chaque ligne n'utilise que des valeurs passées (k >= 24 : on prévoit le lendemain)."""
    out = d.copy()
    for k in lags:
        if k < 24:
            raise ValueError("lag < 24 h : on ne connaît pas encore l'affluence à ce moment-là")
        out[f"lag_{k}"] = d["cnt"].shift(k)
    return out


def time_split(d: pd.DataFrame, test_start: str = "2012-11-01") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Découpe chronologique : tout ce qui précède `test_start` pour apprendre, le reste pour tester."""
    cut = pd.Timestamp(test_start)
    return d[d.index < cut], d[d.index >= cut]
