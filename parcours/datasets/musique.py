"""Projet 4 : familles de morceaux de musique (Spotify, 114 000 titres)."""
from __future__ import annotations

import pandas as pd

from parcours.data import data_dir, fetch

URL = "https://huggingface.co/datasets/maharshipandya/spotify-tracks-dataset/resolve/main/dataset.csv"
FEATURES = ["danceability", "energy", "loudness", "speechiness", "acousticness", "instrumentalness",
            "liveness", "valence", "tempo", "duration_ms"]


def load_tracks() -> pd.DataFrame:
    """Un morceau par ligne (doublons de `track_id` retirés).

    Colonnes : les FEATURES numériques, plus `track_name`, `artists` et `track_genre` pour interpréter les groupes.
    `track_genre` n'est PAS une variable d'apprentissage : on s'en sert après coup pour juger si les familles trouvées ont un sens.
    """
    d = pd.read_csv(fetch(URL, data_dir() / "spotify_tracks.csv"))
    d = d.drop_duplicates("track_id").dropna(subset=FEATURES + ["track_name"])
    d = d[(d["tempo"] > 0) & (d["duration_ms"] > 0)]
    return d[FEATURES + ["track_name", "artists", "track_genre"]].reset_index(drop=True)
