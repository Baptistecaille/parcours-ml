# Projet 5 : reconnaître des dessins faits à la main

**Durée :** environ 2 semaines. **Thème du duel :** un réseau de neurones contre des modèles classiques, et ce qu'on gagne à le coder soi-même.

## Contexte
Quick, Draw ! est un jeu de Google où des millions de personnes dessinent un objet en 20 secondes. Tu travailles sur 10 catégories (chat, chien, maison, arbre, voiture, vélo, soleil, poisson, pomme, avion), 5 000 dessins chacune, en images de 28 × 28 pixels. Charge-les avec `from parcours.datasets.dessins import load_drawings`. Source : Google, licence CC-BY-4.0.

## À faire
1. **Regarde les données :** affiche une grille de dessins. Lesquelles sont difficiles, même pour toi ?
2. **Modèle de base :** quelle est la précision d'un modèle qui devine au hasard ? Et d'une régression logistique sur les pixels, d'une forêt aléatoire ?
3. **Code un réseau de neurones à la main, avec NumPy seulement** (`forward`, `backward`, `step`), sur le modèle de `parcours/reseau_numpy.py` — mais sans le lire d'abord ! Vérifie ton gradient avec une dérivée numérique (différences finies).
4. **Entraîne-le** et trace la perte et la précision par époque, sur l'apprentissage et la validation. Quel pas d'apprentissage (learning rate) marche ? Que se passe-t-il s'il est 10 fois trop grand ? 10 fois trop petit ?
5. **Refais-le avec PyTorch** (`torch.nn`, `torch.optim`) : même architecture, mêmes données. Obtiens-tu les mêmes résultats ? Compte les lignes de code.
6. **Duel :** compare précision, nombre de paramètres et temps d'entraînement des quatre modèles (logistique, forêt, réseau NumPy, réseau PyTorch).
7. **Où le réseau se trompe-t-il ?** Calcule la matrice de confusion. Quelles paires de classes sont confondues ? Est-ce raisonnable ?
8. Évalue le modèle choisi une seule fois sur le test. Remplis `rapport_modele.md`.

## Ce que tu dois savoir faire à la fin
Expliquer la rétropropagation avec tes propres lignes de code, vérifier un gradient, choisir un pas d'apprentissage, lire des courbes d'apprentissage, et juger si un réseau vaut son coût face à un modèle plus simple.

## Pièges
- Un gradient faux ne donne pas d'erreur : le réseau apprend mal sans prévenir. D'où la vérification numérique.
- Une précision d'apprentissage qui monte pendant que celle de validation stagne est du surapprentissage.
