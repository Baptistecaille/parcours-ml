"""Tests de la construction du site (jeu/) à partir des énoncés."""
import json
import shutil
import sys
from pathlib import Path

import pytest

pytest.importorskip("markdown")
RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE / "jeu"))
from build_levels import build_guide, build_levels  # noqa: E402

PROJETS = RACINE / "projets"
ALL_STEPS = ["enonce", "explorer", "tests", "duel", "rapport"]


@pytest.fixture(scope="module")
def levels():
    return build_levels(PROJETS)


def test_un_niveau_par_projet_dans_l_ordre(levels):
    assert [l["id"] for l in levels] == list(range(10))
    assert levels[1]["title"] == "coder ses propres modèles"


def test_le_titre_perd_son_prefixe(levels):
    assert levels[3]["title"] == "ce tir sera-t-il un but ?"
    assert levels[0]["slug"] == "pokedex"


def test_le_sous_titre_est_le_premier_paragraphe_en_texte_brut(levels):
    assert levels[2]["subtitle"].startswith("Durée : environ 2 semaines.")
    assert "**" not in levels[2]["subtitle"]


def test_le_niveau_0_n_a_pas_de_duel(levels):
    assert "duel" not in levels[0]["steps"]
    assert levels[1]["steps"] == ALL_STEPS


def test_le_html_n_a_pas_de_titre_h1(levels):
    for level in levels:
        assert "<h1" not in level["html"] and "<p>" in level["html"]


def _copie_des_enonces(dest: Path) -> Path:
    for enonce in PROJETS.glob("*/enonce.md"):
        (dest / enonce.parent.name).mkdir(parents=True)
        shutil.copy(enonce, dest / enonce.parent.name / "enonce.md")
    return dest


def test_les_corriges_ne_sont_jamais_lus(tmp_path):
    projets = _copie_des_enonces(tmp_path / "projets")
    (projets / "02_joueurs" / "corrige.py").write_text("SECRET = 1")
    (projets / "02_joueurs" / "notes.md").write_text("SECRET")
    assert "SECRET" not in json.dumps(build_levels(projets))


def test_echoue_si_un_projet_manque(tmp_path):
    projets = _copie_des_enonces(tmp_path / "projets")
    shutil.rmtree(projets / "09_final_trail")
    with pytest.raises(ValueError):
        build_levels(projets)


def test_le_guide_a_ses_ancres():
    guide = build_guide(RACINE / "jeu" / "guide.md")
    assert guide["title"] == "Guide du parcours"
    for ancre in ['id="duel"', 'id="fonctions"', 'id="classes"', 'id="classes-abstraites"']:
        assert ancre in guide["html"]
    assert "<h1" not in guide["html"]
