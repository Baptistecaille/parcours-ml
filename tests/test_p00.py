from parcours.datasets.pokedex import load_pokedex


def test_load_pokedex_has_expected_columns():
    d = load_pokedex()
    assert {"name", "type1", "type2", "hp", "attack", "defense", "speed", "generation"} <= set(d.columns)


def test_no_duplicate_names():
    d = load_pokedex()
    assert d["name"].is_unique


def test_has_all_generations_and_many_pokemon():
    d = load_pokedex()
    assert len(d) > 900 and d["generation"].nunique() >= 9
