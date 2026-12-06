# Régression linéaire : cours et exercices corrigés (en Python)

Code de la vidéo **Régression linéaire : cours et exercices corrigés (en Python)** de la chaîne
[IT Skills Maker](https://www.youtube.com/@ItSkillsMaker) : la droite des moindres carrés calculée à la main,
la même droite en Python de trois façons, une régression sur de vraies mesures de freinage, une régression
multiple, et le piège du quartet d'Anscombe.

Tout ce qui est montré dans la vidéo a été exécuté, avec Python 3.13 et scikit-learn 1.9.1 dans un conteneur
Docker. Les versions sont figées dans [`requirements.txt`](requirements.txt).

## Lancer

```
sh demo.sh
```

Docker requis. Le script lance `tout.sh` dans un conteneur `python:3.13.18-slim` jetable (il installe
`requirements.txt`), écrit toutes les sorties et les résultats des tests dans [`preuves/demo.txt`](preuves/demo.txt).

Sans Docker :

```
pip install -r requirements.txt
python exercice1.py
python -m unittest -v test_regression
```

## Les fichiers

| Fichier | Ce qu'il montre |
|---|---|
| `exercice1.py` | exercice 1 : la droite des moindres carrés à la main (révisions et notes, données d'énoncé), résidus, R², prédictions |
| `trois_facons.py` | la même droite avec les formules en NumPy, `np.polyfit` et scikit-learn ; coefficient de corrélation |
| `freinage.py` | exercice 2 : distance d'arrêt selon la vitesse, 50 vraies voitures ; erreurs, modèle physique (réaction + freinage), validation croisée, extrapolation |
| `appartements.py` | exercice 3 : régression multiple sur des appartements (données générées) ; la régression retrouve la règle de prix |
| `anscombe.py` | le piège : quatre jeux de données aux mêmes moyennes, même droite et même R² |
| `test_regression.py` | les tests (GIVEN / WHEN / THEN), aux chiffres exacts de la vidéo |

## Les données

- `donnees/freinage.csv` : jeu `cars` de R (50 voitures, vitesse en miles par heure, distance d'arrêt en pieds),
  mesures des années 1920 publiées par M. Ezekiel, *Methods of Correlation Analysis*, 1930. Converties en km/h et
  en mètres par `freinage.py`.
- `donnees/anscombe.csv` : F. J. Anscombe, « Graphs in Statistical Analysis », *The American Statistician*, 1973.
- Exercice 1 : données d'énoncé, choisies pour que le calcul se fasse de tête.
- Exercice 3 : données générées par `appartements.py`, avec une règle de prix connue.
