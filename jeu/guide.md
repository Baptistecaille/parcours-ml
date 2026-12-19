# Guide du parcours

## Comment jouer {#jouer}

Le parcours compte dix niveaux. Chaque niveau est un projet de machine learning sur un sujet différent, du Pokédex jusqu'au trail. Un niveau se joue toujours de la même façon, en cinq étapes. Tu coches chaque étape quand tu l'as vraiment faite : personne ne vérifie à ta place. Quand toutes les étapes d'un niveau sont cochées, le niveau suivant s'ouvre.

Tout le travail se fait dans le dépôt du parcours, sur ton ordinateur. Ce site ne sert qu'à lire les énoncés et à suivre où tu en es. Ta progression est enregistrée dans ce navigateur : si tu changes d'appareil, elle ne te suit pas.

## Les cinq étapes d'un niveau {#etapes}

### 1. Lire l'énoncé {#enonce}

L'énoncé est en bas de la page de chaque niveau, et aussi dans `projets/NN_nom/enonce.md` du dépôt. Il donne le contexte, la liste de ce qu'il faut faire et ce que tu dois savoir faire à la fin. Lis-le en entier avant d'écrire du code.

### 2. Explorer les données {#explorer}

Ouvre un notebook Jupyter, charge les données avec la fonction indiquée dans l'énoncé et regarde-les : combien de lignes, quelles colonnes, des valeurs manquantes, des valeurs bizarres, la distribution de la cible. Fais quelques graphiques. Le but est de comprendre ce que tu as entre les mains avant d'entraîner quoi que ce soit.

### 3. Faire passer les tests {#tests}

Chaque niveau a un fichier de tests automatiques dans le dossier `tests/` du dépôt (`tests/test_p03.py` pour le niveau 3). Ils vérifient que les données se chargent correctement et qu'il n'y a pas de fuite (par exemple, le même joueur à la fois dans l'apprentissage et dans le test). Lance-les dans un terminal, à la racine du dépôt :

```bash
pytest tests/test_p03.py -v
```

Chaque ligne `PASSED` est un test réussi. Une ligne `FAILED` affiche ce qui ne va pas : corrige, puis relance. L'étape est faite quand tout est vert.

### 4. Gagner le duel {#duel}

Le **duel**, c'est le cœur du parcours : faire s'affronter plusieurs modèles sur exactement les mêmes données, avec la même règle de score, pour choisir le meilleur de façon honnête.

1. **Choisis une métrique** : le score qui dit si un modèle est bon pour ce problème (par exemple l'erreur moyenne en euros pour la valeur d'un joueur).
2. **Mets de côté un jeu de test** (souvent 20 % des données) et ne le regarde plus jusqu'à la fin.
3. **Calcule le score d'un modèle de base** : le plus bête possible, comme « toujours prédire la moyenne ». La fonction `baseline_score` le fait pour toi. Tout modèle sérieux doit le battre.
4. **Choisis 2 ou 3 candidats** (régression linéaire, forêt aléatoire…) et fais-les s'affronter avec `duel` :

```python
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from parcours.duel import duel

resultats = duel(
    {"ridge": Ridge(), "foret": RandomForestRegressor(random_state=0)},
    X_train, y_train,
    cv=5,                                   # validation croisée en 5 plis
    scoring="neg_root_mean_squared_error",  # la métrique
)
print(resultats)  # un modèle par ligne, du meilleur au moins bon
```

Le tableau donne pour chaque modèle son score moyen (`mean`, ici négatif car scikit-learn veut toujours qu'un score plus grand soit meilleur : le plus proche de 0 gagne), son écart-type (`std`) et son temps d'entraînement (`fit_seconds`). La **validation croisée** découpe les données d'apprentissage en 5 morceaux : le modèle apprend sur 4 et est noté sur le 5e, cinq fois de suite. L'écart-type dit à quel point le score varie d'un découpage à l'autre. Si deux modèles sont séparés de moins d'un écart-type, ils sont à égalité : prends le plus simple.

5. **Verdict** : évalue uniquement le modèle gagnant sur le jeu de test, une seule fois. Ce score-là est celui que tu annonces.

L'étape est faite quand tu as un gagnant et que tu sais expliquer pourquoi il a gagné.

### 5. Écrire le rapport {#rapport}

Une page, en suivant le modèle `rapport_modele.md` à la racine du dépôt : la question, la métrique, le modèle de base, le découpage, les candidats, le tableau des résultats, ton choix, son coût et ses limites. Le rapport est ce qui prouve que tu sais *choisir* un modèle, et pas seulement en entraîner un.

## Les mots du parcours {#vocabulaire}

- **Cible** : ce qu'on cherche à prédire (`y`). **Variables** : ce qu'on utilise pour la prédire (`X`).
- **Jeu d'apprentissage** : les données sur lesquelles le modèle apprend. **Jeu de test** : les données mises de côté pour la note finale.
- **Fuite** : quand une information qui ne serait pas disponible en vrai se glisse dans l'apprentissage. Le modèle a l'air excellent, puis s'effondre sur de nouvelles données.
- **Métrique** : la règle qui donne un score à un modèle.
- **Modèle de base** : le modèle le plus simple possible, qui sert de point de comparaison.
- **Validation croisée** : noter un modèle plusieurs fois sur des découpages différents, pour savoir si son score est solide.
- **Corrigé** : `projets/NN_nom/corrige.py`. Ne l'ouvre qu'une fois ton niveau terminé.

## Rappels Python {#python}

Tout le parcours est en Python. Trois notions reviennent partout, surtout dans scikit-learn : les fonctions, les classes et les classes abstraites. Le [niveau 1](#niveau-1) te les fait pratiquer en codant tes propres modèles.

### Les fonctions {#fonctions}

Une fonction est un bloc de code nommé, qui prend des **paramètres** en entrée et **renvoie** un résultat avec `return`. On l'écrit une fois, on l'utilise autant qu'on veut.

```python
def rmse(y_vrai, y_predit):
    """Racine de l'erreur quadratique moyenne."""
    erreurs = [(a - b) ** 2 for a, b in zip(y_vrai, y_predit)]
    return (sum(erreurs) / len(erreurs)) ** 0.5

rmse([10, 20, 30], [12, 18, 33])  # 2.38...
```

Quelques points utiles :

- **Valeurs par défaut** : `def duel(models, X, y, cv, scoring, seed=0)` ; si on ne donne pas `seed`, il vaut 0.
- **Arguments nommés** : `duel(modeles, X, y, cv=5, scoring="r2")` se lit mieux qu'une suite de valeurs sans nom.
- **Annotations de type** : `def rmse(y_vrai: list[float], y_predit: list[float]) -> float:` documente ce qu'on attend, sans rien imposer à l'exécution.
- **Docstring** : la chaîne juste sous `def` explique ce que fait la fonction ; `help(rmse)` l'affiche.
- Une fonction qui n'a pas de `return` renvoie `None`.

### Les classes {#classes}

Une classe regroupe des **données** (les attributs) et les **fonctions qui travaillent dessus** (les méthodes). Chaque objet créé à partir de la classe est une **instance**, avec ses propres attributs. C'est exactement comme ça que marchent les modèles de scikit-learn : `Ridge()` crée une instance, `.fit()` la fait apprendre et `.predict()` l'utilise.

```python
class ModeleMoyenne:
    """Prédit toujours la moyenne vue à l'apprentissage."""

    def __init__(self, arrondi=2):
        self.arrondi = arrondi          # un réglage, fixé à la création

    def fit(self, X, y):
        self.moyenne_ = round(sum(y) / len(y), self.arrondi)  # appris
        return self                      # pour pouvoir enchaîner

    def predict(self, X):
        return [self.moyenne_ for _ in X]

modele = ModeleMoyenne()                 # appelle __init__
modele.fit([[1], [2], [3]], [10, 20, 30])
modele.predict([[4], [5]])               # [20.0, 20.0]
```

- `__init__` est appelée à la création de l'objet. Elle range les réglages dans `self`.
- `self` désigne l'instance en cours : `self.moyenne_` est propre à chaque modèle.
- Dans scikit-learn, un attribut qui finit par `_` (comme `coef_`) est appris pendant `fit`.
- **Héritage** : `class ModeleMediane(ModeleMoyenne):` reprend tout ce que fait `ModeleMoyenne`, et on ne réécrit que ce qui change (par exemple `fit`).

### Les classes abstraites {#classes-abstraites}

Une classe abstraite est un **contrat** : elle dit quelles méthodes une famille de classes doit avoir, sans forcément dire comment elles marchent. On ne peut pas créer d'objet directement à partir d'elle, seulement à partir d'une classe fille qui remplit tout le contrat. En Python, on l'écrit avec le module `abc`.

```python
from abc import ABC, abstractmethod

class ModeleDeBase(ABC):
    """Tout modèle du parcours sait apprendre et prédire."""

    @abstractmethod
    def fit(self, X, y): ...

    @abstractmethod
    def predict(self, X): ...

    def score(self, X, y):               # méthode concrète, partagée
        predictions = self.predict(X)
        return -rmse(y, predictions)

class ModeleMoyenne(ModeleDeBase):
    def fit(self, X, y):
        self.moyenne_ = sum(y) / len(y)
        return self

    def predict(self, X):
        return [self.moyenne_ for _ in X]

ModeleDeBase()      # TypeError : on ne peut pas instancier une classe abstraite
ModeleMoyenne()     # fonctionne : fit et predict sont écrits
```

Pourquoi c'est utile : la fonction `duel` n'a pas besoin de savoir si elle reçoit une régression linéaire ou une forêt. Il lui suffit que chacun respecte le même contrat (`fit`, `predict`). scikit-learn repose sur cette idée : tous ses modèles héritent de `BaseEstimator` et suivent les mêmes méthodes, et c'est pour ça qu'on peut les échanger d'une ligne à l'autre dans un duel. Pour faire entrer ton propre modèle dans un duel, fais-le hériter de `BaseEstimator` (et de `RegressorMixin` ou `ClassifierMixin`) : il remplit alors le contrat complet de scikit-learn.

**Pour t'entraîner** : écris une classe `ModeleMediane` qui hérite de `ModeleDeBase`, puis vérifie qu'oublier `predict` provoque bien une `TypeError` à la création de l'objet.
