# Projet 6 : reconnaître la race de chats et de chiens

**Durée :** environ 2 semaines. **Thème du duel :** apprendre de zéro ou réutiliser un modèle déjà entraîné (transfert d'apprentissage), et ce que coûte chaque choix.

## Contexte
Oxford Pets contient environ 7 300 photos de 37 races (12 de chats, 25 de chiens). Charge-les avec `from parcours.datasets.animaux import load_pets, augment`. Premier chargement : environ 800 Mo à télécharger, une seule fois. Source : Oxford VGG, licence CC-BY-SA-4.0. Une photo est un tableau `(taille, taille, 3)` ; deux photos de la même race peuvent être très différentes.

## À faire
1. Affiche une grille de photos. Qu'est-ce qui rend la tâche difficile (pose, fond, races qui se ressemblent) ?
2. **Modèle de base :** précision du hasard ; puis une régression logistique sur les pixels (images réduites à 32 × 32), éventuellement après une PCA.
3. **Un petit réseau convolutif entraîné de zéro** (trois blocs convolution + ReLU + pooling, puis une couche linéaire) sur des images 64 × 64. Mets de côté 20 % de l'apprentissage pour valider.
4. **Augmentation de données :** entraîne le même réseau avec et sans `augment` (retournements, décalages), *uniquement sur l'apprentissage*. Compare les courbes d'apprentissage et de validation : lequel surapprend ?
5. **Transfert d'apprentissage :** prends un ResNet-18 déjà entraîné sur ImageNet (bibliothèque `timm`, modèle `resnet18.a1_in1k`), utilise-le **sans l'entraîner** pour transformer chaque photo en 512 nombres, puis entraîne une régression logistique par-dessus.
6. **Duel :** compare précision, temps d'entraînement et temps de prédiction des trois approches. Qu'est-ce qui explique l'écart ?
7. Évalue le modèle choisi une seule fois sur le test officiel. Quelles races sont confondues ? Remplis `rapport_modele.md`.

## Ce que tu dois savoir faire à la fin
Construire et entraîner un réseau convolutif, mesurer un surapprentissage, utiliser l'augmentation de données sans fuite, réutiliser un modèle pré-entraîné, et justifier un choix en tenant compte du temps de calcul.

## Pièges
- N'augmente jamais les données de validation ou de test.
- Le réseau pré-entraîné attend des images 224 × 224 normalisées avec la moyenne et l'écart-type d'ImageNet.
- Si le téléchargement du modèle échoue, définis `HF_HUB_DISABLE_XET=1` avant de lancer Python.
