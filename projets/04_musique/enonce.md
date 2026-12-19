# Projet 4 : trouver les familles de morceaux de musique

**Durée :** environ 1 à 2 semaines. **Thème du duel :** juger un modèle quand il n'y a pas de bonne réponse à vérifier.

## Contexte
Spotify décrit chaque morceau par des mesures audio (danse, énergie, tempo, ambiance, acoustique…). Aucun morceau n'est étiqueté « famille » : c'est à toi de les regrouper. Charge-les avec `from parcours.datasets.musique import load_tracks, FEATURES`. La colonne `track_genre` ne sert **pas** à apprendre : tu t'en serviras à la fin pour savoir si tes familles ont un sens.

## À faire
1. Regarde les variables : échelles, distributions, corrélations. Pourquoi faut-il les standardiser avant de regrouper ?
2. **PCA :** combien de composantes pour garder 80 % de l'information ? Que représentent les deux premières (regarde leurs coefficients) ? Trace les morceaux dans ce plan.
3. **Duel entre deux méthodes :** k-means et clustering hiérarchique (sur un échantillon, la méthode est lente). Fais varier le nombre de familles k de 2 à 12.
4. **Évalue sans étiquettes :** score de silhouette, et stabilité (si tu relances avec une autre graine ou un autre échantillon, retrouves-tu les mêmes familles ? Utilise l'indice de Rand ajusté).
5. **Interprète :** pour le k choisi, décris chaque famille avec ses valeurs moyennes. Donne-lui un nom.
6. **Vérification externe :** croise tes familles avec `track_genre`. Quels genres se retrouvent ensemble ? Est-ce cohérent avec ton interprétation ?
7. Remplis `rapport_modele.md`. Dans « Choix », explique comment tu as choisi k alors qu'aucune métrique ne le dit.

## Ce que tu dois savoir faire à la fin
Standardiser, réduire la dimension, regrouper, juger des groupes par plusieurs critères (compacité, stabilité, sens), et avouer qu'il n'y a pas de « bonne » réponse unique.

## Pièges
Un score de silhouette élevé avec k = 2 ne veut pas dire que deux familles sont utiles. Sans standardisation, la durée (en millisecondes) écrase tout le reste.
