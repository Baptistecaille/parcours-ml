# Projet 2 : prédire la valeur d'un joueur de foot

**Durée :** environ 2 semaines. **Premier duel** de modèles.

## Contexte
Les données FIFA 23 donnent, pour environ 19 000 joueurs, leurs caractéristiques (âge, taille, note globale, vitesse, tir…) et leur valeur marchande en euros. Tu vas construire un modèle qui estime cette valeur, puis décider lequel est le meilleur.

Premier téléchargement : environ 720 Mo (une seule fois, ensuite mis en cache). Charge les données avec `from parcours.datasets.joueurs import load_players`.

## À faire
1. **Regarde la cible.** La valeur va de quelques milliers d'euros à plus de 100 millions. Trace sa distribution, puis celle de son logarithme. Quelle version vas-tu prédire, et pourquoi ?
2. **Choisis une métrique** (par exemple l'erreur quadratique moyenne sur le log de la valeur) et explique ton choix en deux phrases.
3. **Mets de côté 20 % de joueurs pour le test, et ne les regarde plus** avant la toute fin.
4. **Modèle de base :** prédire toujours la moyenne. Quel score ? Tout le reste doit le battre.
5. **Candidats :** régression linéaire, Ridge ou Lasso (règle le paramètre sans toucher au test), forêt aléatoire, gradient boosting. Compare-les avec `parcours.duel.duel` (validation croisée, écart-type).
6. **Fuite de données :** la colonne `wage_eur` (salaire) est-elle une information qu'on aurait *avant* de connaître la valeur ? Compare les scores avec et sans. La différence te surprend-elle ? Qu'est-ce que cela dit de la façon dont la valeur est fabriquée dans le jeu ? Fais la même comparaison sans `overall` ni `potential`.
7. **Surapprentissage :** compare le score d'apprentissage et le score de validation de la forêt aléatoire. Que se passe-t-il quand tu augmentes la profondeur ?
8. **Verdict :** évalue *uniquement* le modèle choisi sur le test. Remplis `rapport_modele.md` (une page).

## Ce que tu dois savoir faire à la fin
Séparer apprentissage et test sans fuite, faire une validation croisée, lire un écart-type, repérer une variable trop proche de la cible, et justifier un choix de modèle par plus qu'un chiffre.

## Pièges
- Le test ne sert qu'une fois. Si tu changes de modèle après l'avoir regardé, il n'est plus un test.
- Un écart de 0,01 entre deux modèles est-il plus grand que l'écart-type ? Sinon, ils sont à égalité.
