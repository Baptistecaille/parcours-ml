from parcours.datasets.joueurs import WAGE, load_players


def test_no_target_leak():
    X, y = load_players()
    assert "release_clause_eur" not in X.columns and "value_eur" not in X.columns
    assert WAGE in X.columns  # gardée exprès, l'énoncé demande de la discuter


def test_one_row_per_player_so_no_player_in_both_sets():
    X, y = load_players()
    assert len(X) == len(y) > 15000
    # on a gardé la dernière mise à jour de chaque joueur : l'index suffit à découper sans fuite
    assert X.index.is_unique


def test_target_positive_and_features_numeric():
    X, y = load_players()
    assert (y > 0).all()
    assert all(str(t) != "object" for t in X.dtypes)
