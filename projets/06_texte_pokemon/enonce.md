# Projet 6 : deviner le type d'un Pokémon d'après sa description

**Durée :** environ 2 semaines. **Thème du duel :** représenter du texte, et savoir quand un modèle simple gagne.

## Contexte
Chaque Pokémon a plusieurs descriptions dans son Pokédex (une par version du jeu), en anglais : « Il vit près des volcans et crache du feu… ». Peut-on retrouver son premier type (Feu, Eau, Plante… 18 types) à partir du texte seul ? Charge les données avec `from parcours.datasets.pokemon_texte import load_descriptions` : tu obtiens `(textes, types, groupes)`. Le nom du Pokémon est masqué (`[NOM]`) dans son propre texte. Les descriptions viennent de PokéAPI.

## À faire
1. **Regarde les textes :** longueur, mots les plus fréquents par type. Certains types sont-ils plus faciles que d'autres ?
2. **Modèle de base :** quelle précision en répondant toujours le type le plus fréquent ? Quelle précision « macro » (moyenne par type) ?
3. **Découpe par chaînes d'évolution** (`groupes`), pas par Pokémon : Pichu, Pikachu et Raichu ont des textes presque identiques. Que se passerait-il si tu les séparais entre apprentissage et test ?
4. **Candidats :**
   - **TF-IDF + régression logistique** (mots et paires de mots) ;
   - **TF-IDF + SVD** (analyse sémantique latente) + régression logistique : le texte résumé en 100 nombres appris sur le corpus ;
   - **Plongements d'un petit transformer pré-entraîné** (`sentence-transformers`, modèle `all-MiniLM-L6-v2`) + régression logistique.
   Compare-les avec `parcours.duel.duel` (validation croisée par groupes).
5. **Interprète le meilleur :** quels mots pèsent le plus pour chaque type (coefficients de la régression) ? Est-ce que ce sont de vrais indices (« flames », « water ») ou des accidents ?
6. **Coût :** temps d'entraînement, taille du modèle, besoin d'internet. Le transformer vaut-il son coût ?
7. Évalue le modèle choisi une seule fois sur le test. Remplis `rapport_modele.md`.

## Ce que tu dois savoir faire à la fin
Transformer du texte en nombres de plusieurs façons, éviter une fuite entre textes quasi identiques, lire les coefficients d'un modèle linéaire, et dire quand un modèle simple suffit.

## Pièges
- Un transformer plus gros n'est pas forcément meilleur sur un corpus de 1 000 textes.
- Si tu ne masques pas le nom du Pokémon, certains textes se devinent par leur seul nom.
