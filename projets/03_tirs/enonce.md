# Projet 3 : ce tir sera-t-il un but ?

**Durée :** environ 2 semaines. **Thème du duel :** les classes déséquilibrées et le choix d'un seuil.

## Contexte
Les données ouvertes de StatsBomb décrivent chaque tir de trois grands tournois (Coupes du monde 2018 et 2022, Euro 2020) : où il a été tiré, avec quoi, sous quelle pression. Environ 10 % des tirs finissent au fond. Tu vas construire un modèle de « buts attendus » (xG) et décider ce qu'il vaut.

Charge les données avec `from parcours.datasets.tirs import load_shots, NON_FEATURES`. Les colonnes de `NON_FEATURES` ne servent pas à l'apprentissage : `match_id` sert à découper, `xg_statsbomb` est le propre modèle de StatsBomb.

**Si tu publies tes résultats**, cite StatsBomb comme source et utilise leur logo (condition de leur licence).

## À faire
1. **Un modèle qui répond toujours « pas but »** a quelle précision ? Que pense-tu de cette métrique pour ce problème ?
2. **Choisis une métrique** adaptée (l'aire sous la courbe précision-rappel, ou la perte logarithmique) et explique ton choix.
3. **Découpe par matchs**, pas par tirs : pourquoi ? Utilise `GroupShuffleSplit` pour le test, `GroupKFold` pour la validation croisée.
4. **Penaltys :** ils sont marqués dans environ 70 % des cas et faussent tout. Décide de ce que tu en fais (les garder, les retirer, les traiter à part) et justifie.
5. **Candidats :** régression logistique (sur distance et angle seulement, puis sur tout), arbre de décision, gradient boosting. Compare-les avec `parcours.duel.duel` (avec `groups=`).
6. **Calibration :** quand ton modèle dit « 30 % », y a-t-il environ 30 % de buts ? Trace la courbe de calibration.
7. **Compare à StatsBomb :** ton meilleur modèle fait-il aussi bien que leur xG ? (Compare sur le même test.)
8. **Seuil :** pour décider d'afficher « grosse occasion » à l'écran, il faut un seuil. Rater une vraie occasion coûte 5, signaler une fausse coûte 1. Quel seuil minimise le coût, trouvé sur la validation et appliqué au test ?
9. Remplis `rapport_modele.md`.

## Ce que tu dois savoir faire à la fin
Voir pourquoi la précision ne dit rien quand les classes sont déséquilibrées, utiliser une métrique de probabilité, découper en groupes, calibrer un modèle et choisir un seuil à partir d'un coût.

## Pièges
- Découper par tir fait fuiter l'information d'un match vers l'autre (même équipe, même gardien).
- Choisir le seuil sur le test, c'est tricher.
