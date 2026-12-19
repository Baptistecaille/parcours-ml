import numpy as np

from parcours.datasets.musique import FEATURES, load_tracks


def test_all_features_numeric_and_no_nan():
    d = load_tracks()
    f = d[FEATURES]
    assert not f.isna().any().any()
    assert all(np.issubdtype(t, np.number) for t in f.dtypes)


def test_enough_tracks_and_genres():
    d = load_tracks()
    assert len(d) > 50000 and d["track_genre"].nunique() > 50
