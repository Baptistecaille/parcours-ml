# Projet 8 : projet final dans le monde du trail

**Durée :** 3 à 4 semaines. **Il n'y a pas de corrigé : le sujet, c'est toi qui le choisis.** Tout ce que tu as appris sert ici, et le rapport de décision (`rapport_modele.md`) est le livrable.

## Contraintes
Ton projet doit :
1. porter sur le trail (course, coureurs, parcours, entraînement, matériel, météo…) ;
2. utiliser des données **que tu peux montrer** (publiques, ou les tiennes si tu les anonymises) ;
3. comparer **au moins trois modèles**, dont un modèle de base très simple ;
4. s'appuyer sur un découpage des données qui évite les fuites, et qui correspond à l'usage réel (prévoir une course future ? un nouveau coureur ?) ;
5. se terminer par un rapport d'une page qui dit quel modèle tu choisis, ce qu'il coûte et jusqu'où il est fiable.

## Idées de départ (tu peux en inventer d'autres)
- **Les résultats de l'UTMB 2003-2024** (déjà prêts : `from parcours.datasets.trail import load_utmb, add_history`). Un coureur va-t-il abandonner ? En combien de temps va-t-il finir, d'après ses éditions précédentes ? Voir `exemple.ipynb` pour le niveau attendu.
- **Tes propres sorties** (export de ta montre ou de Strava : fichiers GPX ou FIT). Prévoir ton allure ou ta fréquence cardiaque sur un parcours d'après son profil de dénivelé. Une idée aussi : prévoir à partir des 10 premiers km si tu vas finir ta sortie longue en bonne forme.
- **Une course que tu connais :** ouvre les résultats publics d'une course près de chez toi et pose-lui une question.
- **Météo et course :** les conditions du jour expliquent-elles les abandons d'une édition ? (Attention : peu d'éditions, donc peu d'exemples : dis-le.)

## Grille de relecture (tu t'en sers avant de rendre)
| Critère | Question |
| --- | --- |
| Question | Est-elle précise, et sert-elle à quelqu'un ? |
| Données | Sais-tu d'où elles viennent, ce qu'elles ne contiennent pas, et comment elles ont pu être biaisées ? |
| Modèle de base | Existe-t-il, et est-il battu de manière nette (écart supérieur à l'écart-type) ? |
| Fuite | As-tu vérifié qu'aucune variable n'est connue seulement après l'événement à prédire ? |
| Honnêteté | Le rapport dit-il ce que le modèle **ne sait pas** faire ? |

## Piège principal
Un jeu de données de trail est souvent petit ou pauvre en informations. Ce n'est pas un échec : un bon rapport explique pourquoi les prévisions restent modestes, et ce qu'il faudrait de plus pour mieux faire.
