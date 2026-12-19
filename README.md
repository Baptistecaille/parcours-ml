# Parcours Python, ML et deep learning par projets

Dix projets courts (environ 2 semaines chacun). La plupart se terminent par un duel de modèles et un rapport d'une page (`rapport_modele.md`).

## Installation

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,notebooks]"      # ajouter ",dl" à partir du projet 5 (PyTorch, timm, sentence-transformers)
pytest                                  # les tests téléchargent les données au premier lancement
```

Les tests du projet 1 (`tests/test_p01.py`) vérifient ton propre code : ils échouent tant que tu n'as pas rempli `projets/01_objets/mes_modeles.py`, c'est normal.

Les données sont mises en cache dans `~/.cache/parcours` (variable `PARCOURS_DATA` pour changer d'endroit). Premiers téléchargements : projet 2 environ 720 Mo, projet 6 environ 800 Mo, les autres sont légers.
Si un modèle de Hugging Face refuse de se télécharger, lance Python avec `HF_HUB_DISABLE_XET=1`.

Les corrigés (`projets/*/corrige.py`) se transforment en notebooks exécutés avec `python tools/build_notebooks.py` (environ 10 minutes pour tout le parcours, dont 6 pour le projet 6).

## Façon de travailler

1. Lire `projets/NN_nom/enonce.md`.
2. Explorer dans un notebook, puis déplacer ce qui doit se rejouer dans un script.
3. Faire le duel avec `parcours.duel.duel` : un modèle de base, puis 2 à 3 candidats.
4. Écrire le rapport en suivant `rapport_modele.md`.
5. Un commit par étape, avec un message qui dit ce qui a changé.

## Projets

0 Pokédex · 1 coder ses propres modèles (fonctions, classes, classes abstraites) · 2 valeur d'un joueur de foot · 3 ce tir sera-t-il un but · 4 familles de morceaux de musique · 5 dessins Quick, Draw ! · 6 chats et chiens · 7 type d'un Pokémon d'après sa description · 8 affluence de vélos en libre-service · 9 projet final dans le trail

Les sources et licences des données sont dans `SOURCES.md`.

## Le site du parcours

Le dossier `jeu/` contient un site façon jeu : une carte des dix projets en niveaux, les énoncés, des étapes à cocher et un guide (le duel expliqué, rappels Python). Il est publié sur GitHub Pages à chaque push sur `main` : https://baptistecaille.github.io/parcours-ml/

Les niveaux sont reconstruits à partir des `projets/*/enonce.md` au moment de la publication : modifier un énoncé suffit. Le guide se modifie dans `jeu/guide.md`. Le site ne lit jamais les corrigés.

Pour le voir en local : `python jeu/build_levels.py`, puis `python -m http.server -d jeu/site` et ouvrir http://localhost:8000.
