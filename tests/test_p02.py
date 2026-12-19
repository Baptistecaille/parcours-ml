from sklearn.model_selection import GroupShuffleSplit, StratifiedShuffleSplit

from parcours.datasets.tirs import NON_FEATURES, load_shots


def test_class_balance_is_imbalanced():
    X, y = load_shots()
    assert 0.05 < y.mean() < 0.20 and len(y) > 3000


def test_split_is_stratified():
    X, y = load_shots()
    tr, te = next(StratifiedShuffleSplit(1, test_size=0.2, random_state=0).split(X, y))
    assert abs(y.iloc[tr].mean() - y.iloc[te].mean()) < 0.01


def test_group_split_keeps_matches_apart():
    X, y = load_shots()
    tr, te = next(GroupShuffleSplit(1, test_size=0.2, random_state=0).split(X, y, groups=X["match_id"]))
    assert not set(X["match_id"].iloc[tr]) & set(X["match_id"].iloc[te])


def test_features_exclude_ids_and_numeric():
    X, y = load_shots()
    feats = X.drop(columns=NON_FEATURES)
    assert all(str(t) != "object" for t in feats.dtypes) and not feats.isna().any().any()
