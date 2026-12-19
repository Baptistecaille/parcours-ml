# Projet 0 : explorer le Pokédex

**Durée :** environ 1 semaine. **Pas de duel ici** : c'est l'échauffement pour pandas, matplotlib, les notebooks et git.

## Contexte
Tu as les statistiques de base de plus de 900 Pokémon. Avant de faire un modèle, on apprend à regarder des données.

## À faire
1. Crée un dépôt git pour tes projets et fais ton premier commit.
2. Charge les données avec `from parcours.datasets.pokedex import load_pokedex`. Combien de lignes, de colonnes ? Quels types de colonnes ?
3. Repère les valeurs manquantes. La colonne `type2` en a beaucoup : pourquoi, et est-ce un problème ?
4. Réponds avec pandas (`groupby`, `sort_values`, `value_counts`) :
   - Quel type a la meilleure attaque moyenne ? Et la pire vitesse moyenne ?
   - Quels sont les 5 Pokémon les plus rapides ? Les 5 plus résistants (`hp` + `defense`) ?
   - Les stats augmentent-elles d'une génération à l'autre ?
5. Fais **4 graphiques** lisibles (titres, axes, unités) : un histogramme, un diagramme en barres par type, un nuage de points (par exemple attaque contre défense), une boîte à moustaches par génération.
6. Écris 5 lignes de conclusion : qu'est-ce qui te surprend ? Quelle stat te semble la plus utile pour prévoir le type d'un Pokémon ?

## Ce que tu dois savoir faire à la fin
Lire un tableau avec pandas, filtrer, regrouper, trier, tracer des graphiques propres, et enregistrer ton travail avec git.

## Pièges
Une moyenne peut cacher de grandes différences : regarde aussi l'écart-type et la distribution. Ne conclus rien d'un type qui a 3 Pokémon seulement.
