# Projet 1 : coder ses propres modèles

**Durée :** environ 1 à 2 semaines. **Thème du duel :** écrire soi-même des fonctions, des classes et une classe abstraite, puis faire s'affronter ses propres modèles.

## Contexte
Dans les projets suivants, tu utiliseras les modèles de scikit-learn : `Ridge()`, `RandomForestRegressor()`… Ils marchent tous de la même façon (`fit`, puis `predict`) parce qu'ils respectent le même contrat. Ici, tu vas construire ce mécanisme toi-même, en petit, pour comprendre ce qu'il y a dessous.

Le sujet : prévoir les points de vie (`hp`) d'un Pokémon à partir de ses cinq autres statistiques (`attack`, `defense`, `sp_atk`, `sp_def`, `speed`). Charge les données avec `from parcours.datasets.pokedex import load_pokedex`.

Tout ton code va dans `projets/01_objets/mes_modeles.py`. Chaque fonction et chaque classe y est déjà annoncée avec ce qu'elle doit faire. Tu as droit à NumPy, mais pas à scikit-learn (sauf pour le bonus). Le guide du site rappelle les bases sur les fonctions, les classes et les classes abstraites.

## À faire
1. **Les fonctions.** Écris `rmse`, `mae` (lèvent une `ValueError` si les deux listes n'ont pas la même taille), `decouper` (mélange puis sépare apprentissage et test, avec une graine pour toujours obtenir le même découpage) et `plis` (découpe les lignes en k plis pour la validation croisée).
2. **La classe abstraite.** Fais de `Modele` une classe abstraite avec le module `abc` : `fit` et `predict` sont abstraites, `score` est concrète et renvoie `-rmse`. Vérifie dans un notebook que `Modele()` provoque une `TypeError`, et qu'une classe fille qui oublie `predict` en provoque une aussi.
3. **Les classes filles.** Écris trois modèles qui héritent de `Modele` :
   - `ModeleMoyenne` : prédit toujours la moyenne. C'est ton modèle de base.
   - `KPlusProchesVoisins(k)` : prédit la moyenne des `hp` des k Pokémon les plus proches.
   - `RegressionLineaire` : les moindres carrés, avec `np.linalg.lstsq` (tu as fait la théorie en prépa).
   Chaque `fit` renvoie `self`, et ce qui est appris se range dans un attribut qui finit par `_` (`moyenne_`, `coef_`).
4. **Les tests.** Lance `pytest tests/test_p01.py -v`. Ils échouent tous au début : c'est normal, ils vérifient ton fichier. Avance jusqu'à ce qu'ils soient tous verts.
5. **Le duel à la main.** Écris `mini_duel`, qui note chaque modèle sur les mêmes plis et les classe du meilleur au moins bon. Mets 20 % des Pokémon de côté avec `decouper`, puis fais s'affronter la moyenne, la régression linéaire et les voisins (essaie plusieurs `k`) sur le reste.
6. **Verdict.** Choisis un modèle, évalue-le une seule fois sur le test, et remplis `rapport_modele.md`. Est-ce que l'écart entre les deux premiers est plus grand que l'écart-type ?
7. **Bonus.** Écris `KPlusProchesVoisinsSklearn`, qui hérite de `RegressorMixin` et `BaseEstimator`, et fais-le entrer dans `parcours.duel.duel` face à `KNeighborsRegressor` de scikit-learn. Les deux devraient donner presque le même score.

## Ce que tu dois savoir faire à la fin
Écrire une fonction avec des paramètres par défaut et qui signale ses erreurs, écrire une classe avec `__init__`, des attributs et des méthodes, utiliser l'héritage, et expliquer à quoi sert une classe abstraite. Et comprendre pourquoi un duel peut comparer des modèles très différents : ils respectent tous le même contrat.

## Pièges
- `fit` doit renvoyer `self`, sinon `modele.fit(X, y).predict(X)` ne marche pas.
- Les voisins se comparent par distance : une statistique à grande échelle pèserait plus que les autres. Ici elles ont des échelles proches, mais pose-toi la question.
- Sans graine fixe, ton découpage change à chaque lancement et tes résultats aussi.
