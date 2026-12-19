from sklearn.model_selection import GroupShuffleSplit

from parcours.datasets.pokedex import load_pokedex
from parcours.datasets.pokemon_texte import load_descriptions


def test_one_text_per_pokemon():
    texts, labels, groups = load_descriptions()
    assert len(texts) == len(labels) == len(groups) > 900
    assert len(set(labels)) == 18 and all(len(t) > 50 for t in texts)


def test_evolutions_not_split_across_train_and_test():
    texts, labels, groups = load_descriptions()
    assert len(set(groups)) < len(groups) * 0.8  # il y a bien des familles d'évolution
    tr, te = next(GroupShuffleSplit(1, test_size=0.2, random_state=0).split(texts, labels, groups))
    assert not {groups[i] for i in tr} & {groups[i] for i in te}


def test_own_name_is_masked():
    texts, labels, groups = load_descriptions()
    names = load_pokedex().set_index("id")["name"]
    assert sum("pikachu" in t.lower() for t in texts) < 5  # seul un autre Pokémon peut citer Pikachu (Pichu, Raichu...)
    assert any("[NOM]" in t for t in texts)
