# Rapport de duel : un coureur de l'UTMB va-t-il abandonner ?

*Exemple du niveau attendu. Chiffres produits par `exemple.ipynb`. Données : résultats de l'UTMB 2017-2024, archive Hugging Face `pablosastregarau/utmb_results_archives` (licence MIT, données des organisateurs).*

**Question.** Parmi les coureurs au départ d'une édition de l'UTMB, lesquels risquent d'abandonner ? Cela servirait à un organisateur pour dimensionner les postes de ravitaillement et de secours.

**Métrique.** Aire sous la courbe précision-rappel (le taux d'abandon est de 31 à 39 %, donc la précision seule ne dirait presque rien) et perte logarithmique, parce qu'on veut des probabilités fiables.

**Modèle de base.** Donner à tout le monde le taux moyen d'abandon des éditions passées : aire précision-rappel 0,340, perte logarithmique 0,642 (validation).

**Découpage.** Les abandons ne sont enregistrés qu'à partir de 2017 (avant, seuls les arrivants sont listés) : on garde 2017-2024. Validation : on apprend sur sept éditions et on teste sur celle qu'on a laissée de côté, tour à tour. Test final : 2024, jamais regardée avant. Ce découpage imite le vrai usage (prévoir une édition à venir). Une validation aléatoire serait trop optimiste.

**Candidats.** Régression logistique sur le profil seul (sexe, tranche d'âge, pays) ; régression logistique sur le profil et l'historique (départs, taux d'arrivée et meilleur temps des éditions *précédentes*) ; gradient boosting avec les mêmes variables.

| Modèle | PR-AUC (validation) | Écart-type | Perte logarithmique (validation) |
| --- | --- | --- | --- |
| Base (taux moyen) | 0,340 | 0,026 | 0,642 |
| Logistique, profil | 0,451 | 0,028 | 0,628 |
| Logistique, profil et historique | 0,458 | 0,031 | 0,625 |
| Gradient boosting, profil et historique | 0,468 | 0,029 | 0,621 |

**Choix.** Les trois modèles se valent : l'écart entre le premier et le troisième (0,017 en PR-AUC) est plus petit que l'écart-type (environ 0,03). Ils battent nettement le modèle de base (+0,11), mais pas entre eux. On garde donc la **régression logistique sur le profil**, qui est la plus simple et dont on peut lire les coefficients. Sur 2024, le gradient boosting fait 0,503 de PR-AUC contre 0,362 pour le taux moyen ; on ne le retient pas car l'avantage observé en validation est dans le bruit.

**Coût et limites.** Les modèles apprennent en moins d'une seconde. Mais :
- le taux d'abandon change selon l'édition (31 % en 2018, 39 % en 2019) pour des raisons de météo et de parcours que ni le profil ni l'historique ne contiennent : la prévision d'une édition reste incertaine, même avec un bon modèle ;
- il manque les variables qui comptent le plus (entraînement récent, blessures, conditions du jour) ;
- le modèle ne dit rien d'un coureur sans historique à l'UTMB, qui est précisément le cas le plus fréquent.

**Ce qu'il faudrait de plus pour mieux faire :** les temps de passage aux points de contrôle de l'édition (ils annoncent un abandon avec plusieurs heures d'avance), et la météo de chaque édition.
