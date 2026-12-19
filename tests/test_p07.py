import numpy as np
import pandas as pd
import pytest

from parcours.datasets.velos import add_lags, load_bikes, time_split


def test_split_is_chronological():
    train, test = time_split(load_bikes())
    assert train.index.max() < test.index.min() and len(test) > 1000


def test_lag_features_use_only_past_values():
    d = load_bikes()
    a = add_lags(d)
    b = d.copy()
    b.loc[b.index > "2012-06-01", "cnt"] = -1  # on change le futur
    c = add_lags(b)
    before = a.index <= "2012-06-01"
    pd.testing.assert_frame_equal(a[before].filter(like="lag_"), c[before].filter(like="lag_"))


def test_lag_below_24h_is_refused():
    with pytest.raises(ValueError):
        add_lags(load_bikes(), lags=(1,))


def test_series_is_complete_hourly_with_known_gaps():
    d = load_bikes()
    assert (d.index.to_series().diff().dropna() == pd.Timedelta(hours=1)).all()
    assert 100 < d["cnt"].isna().sum() < 250 and not d[["temp", "hum"]].isna().any().any()
