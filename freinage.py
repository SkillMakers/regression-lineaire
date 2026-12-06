"""Exercice 2 : distance d'arrêt selon la vitesse, sur de vraies mesures.

Jeu « cars » de R : 50 voitures mesurées dans les années 1920 (Ezekiel, 1930).
Le fichier garde les unités d'origine (miles/h et pieds) ; on convertit en km/h et en mètres.
"""
from pathlib import Path

import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold, cross_val_score

FICHIER = Path(__file__).parent / "donnees" / "freinage.csv"


def charger():
    """Renvoie (vitesses en km/h, distances en mètres)."""
    mph, pieds = np.loadtxt(FICHIER, delimiter=",", skiprows=1, unpack=True)
    return mph * 1.609344, pieds * 0.3048


def droite():
    """Modèle 1 : distance = a × vitesse + b."""
    v, d = charger()
    X = v.reshape(-1, 1)
    return LinearRegression().fit(X, d), X, d


def physique():
    """Modèle 2 : distance = a × vitesse + k × vitesse², sans constante.

    Distance d'arrêt = distance parcourue pendant le temps de réaction (proportionnelle à v)
    + distance de freinage (proportionnelle à v², à force de freinage constante).
    C'est encore une régression linéaire : linéaire en a et k, avec deux colonnes v et v².
    """
    v, d = charger()
    X = np.column_stack([v, v ** 2])
    return LinearRegression(fit_intercept=False).fit(X, d), X, d


def erreur_validation_croisee(modele, X, d):
    """Erreur moyenne absolue en validation croisée à 5 plis (mêmes plis pour tous)."""
    plis = KFold(n_splits=5, shuffle=True, random_state=0)
    scores = cross_val_score(modele, X, d, cv=plis,
                             scoring="neg_mean_absolute_error")
    return -scores.mean()


def main():
    v, d = charger()
    print(f"{len(v)} voitures, de {v.min():.0f} à {v.max():.0f} km/h, "
          f"distances de {d.min():.1f} à {d.max():.1f} m")
    a24 = d[np.isclose(v, 15 * 1.609344)]
    print(f"à 24 km/h : {len(a24)} voitures, de {a24.min():.1f} à {a24.max():.1f} m")

    m1, X1, _ = droite()
    a, b = m1.coef_[0], m1.intercept_
    p1 = m1.predict(X1)
    print(f"droite : distance = {a:.2f} × vitesse {b:+.1f}")
    print(f"R² = {r2_score(d, p1):.2f}   erreur moyenne absolue = "
          f"{mean_absolute_error(d, p1):.1f} m   RMSE = "
          f"{root_mean_squared_error(d, p1):.1f} m")
    print(f"à 30 km/h : {a * 30 + b:.1f} m   à 0 km/h : {b:.1f} m")

    m2, X2, _ = physique()
    ar, k = m2.coef_
    p2 = m2.predict(X2)
    print(f"physique : distance = {ar:.3f} × vitesse + {k:.4f} × vitesse²")
    print(f"temps de réaction trouvé : {ar * 3.6:.2f} s")
    print(f"R² = {r2_score(d, p2):.2f}   erreur moyenne absolue = "
          f"{mean_absolute_error(d, p2):.1f} m   à 0 km/h : 0 m")

    print("validation croisée, erreur moyenne absolue : droite "
          f"{erreur_validation_croisee(LinearRegression(), X1, d):.1f} m, "
          "physique "
          f"{erreur_validation_croisee(LinearRegression(fit_intercept=False), X2, d):.1f} m")
    print(f"à 50 km/h (hors des données) : droite {a * 50 + b:.1f} m, "
          f"physique {m2.predict([[50, 50 ** 2]])[0]:.1f} m")


if __name__ == "__main__":
    main()
