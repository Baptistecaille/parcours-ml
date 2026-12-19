# Projet 7 : prévoir l'affluence des vélos en libre-service

**Durée :** environ 2 semaines. **Thème du duel :** valider une prévision *dans le temps*, sans regarder le futur.

## Contexte
Capital Bikeshare (Washington) a enregistré, heure par heure pendant deux ans (2011-2012), le nombre de vélos loués, avec la météo et le calendrier. On veut prévoir **l'affluence d'une heure donnée la veille**, pour réajuster le nombre de vélos par station.

Charge les données avec `from parcours.datasets.velos import load_bikes, add_lags, time_split`. Ce sont des vélos de Washington, pas de Paris : discute si ça change quelque chose pour la ville de ton choix.

## À faire
1. **Regarde la série :** tendance, cycle de la journée, de la semaine, de l'année. Où sont les 165 heures manquantes ? Qu'en fais-tu ?
2. **Modèle de base :** « même heure hier » et « même heure la semaine dernière ». Quels scores ? Lequel est meilleur, et pourquoi ?
3. **Découpe dans le temps :** `time_split` met la fin de 2012 de côté pour le test. Pourquoi ne faut-il surtout pas mélanger les heures au hasard ?
4. **Variables de retard :** `add_lags` ajoute l'affluence 24 h, 48 h et 168 h avant. Pourquoi refuse-t-elle un retard de 1 heure ?
5. **Candidats :** gradient boosting avec ces variables ; puis un petit réseau récurrent (GRU) en PyTorch qui lit les 7 jours précédents. Compare avec une validation à fenêtre croissante (`TimeSeriesSplit`).
6. **Où le modèle se trompe-t-il ?** Trace les erreurs par heure du jour et par jour de la semaine. Que se passe-t-il les jours fériés ?
7. Évalue le modèle choisi une seule fois sur le test. Remplis `rapport_modele.md`.

## Ce que tu dois savoir faire à la fin
Construire des variables de retard sans fuite, valider dans l'ordre du temps, comparer à des prévisions naïves (souvent difficiles à battre) et lire les erreurs d'un modèle par tranche.

## Pièges
- Une validation croisée classique (aléatoire) donne un score trop beau : une heure est entourée d'heures presque identiques dans l'apprentissage.
- Le modèle le plus compliqué n'est pas forcément meilleur que « même heure la semaine dernière ».
