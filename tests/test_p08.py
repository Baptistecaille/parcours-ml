import pandas as pd

from parcours.datasets.trail import FIRST_YEAR_WITH_DNF, add_history, load_utmb


def test_load_has_expected_shape():
    d = load_utmb()
    assert len(d) > 30000 and {"runner", "year", "finished", "seconds"} <= set(d.columns)
    assert d["year"].min() == 2003 and 2020 not in set(d["year"])


def test_dnf_only_recorded_from_2017():
    d = load_utmb()
    assert d[d.year < FIRST_YEAR_WITH_DNF]["finished"].eq(1).all()
    assert 0.2 < 1 - d[d.year >= FIRST_YEAR_WITH_DNF]["finished"].mean() < 0.5


def test_history_uses_only_earlier_editions():
    d = load_utmb()
    h = add_history(d)
    # on trafique les éditions 2023-2024 : l'historique des lignes antérieures à 2023 ne doit pas bouger
    d2 = d.copy()
    d2.loc[d2.year >= 2023, ["finished", "seconds"]] = [1, 1.0]
    h2 = add_history(d2)
    cols = [c for c in h.columns if c.startswith("prev_")]
    old = h.year < 2023
    pd.testing.assert_frame_equal(h.loc[old, cols], h2.loc[old, cols])


def test_history_counts_are_consistent():
    h = add_history(load_utmb())
    assert (h.prev_finishes <= h.prev_starts).all()
    assert (h.prev_starts == 0).sum() > 10000 and h.loc[h.prev_starts == 0, "prev_finish_rate"].isna().all()
