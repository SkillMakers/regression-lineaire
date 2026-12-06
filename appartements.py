"""Exercice 3 : régression linéaire multiple sur des appartements.

Données GÉNÉRÉES (pas de vraies annonces) : on fixe nous-mêmes la règle de prix,
puis on vérifie que la régression la retrouve à partir des seules données.
"""
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split

COLONNES = ["surface (m²)", "étage", "distance au centre (km)"]
# La règle cachée : 40 000 € + 3 000 €/m² + 2 000 €/étage - 8 000 €/km, plus un bruit.
VRAIS = {"constante": 40_000, "coefficients": [3_000, 2_000, -8_000]}


def generer(n=200, graine=0):
    """Renvoie X (n lignes, 3 colonnes) et le prix y, avec un bruit de 20 000 € d'écart type."""
    rng = np.random.default_rng(graine)
    X = np.column_stack([
        rng.uniform(20, 120, n),        # surface
        rng.integers(0, 9, n),          # étage, de 0 à 8
        rng.uniform(0.5, 15, n),        # distance au centre
    ])
    y = VRAIS["constante"] + X @ VRAIS["coefficients"] + rng.normal(0, 20_000, n)
    return X, y


def entrainer(graine=0):
    """Renvoie (modèle, R² sur le test, erreur moyenne absolue sur le test, tailles entraînement / test)."""
    X, y = generer(graine=graine)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=graine)
    modele = LinearRegression().fit(X_train, y_train)
    pred = modele.predict(X_test)
    tailles = (len(X_train), len(X_test))
    return modele, modele.score(X_test, y_test), mean_absolute_error(y_test, pred), tailles


def main():
    X, _ = generer()
    modele, r2, mae, (n_train, n_test) = entrainer()
    print(f"{len(X)} appartements (données générées), {n_train} pour l'entraînement, "
          f"{n_test} pour le test")
    print(f"constante : {modele.intercept_:8.0f} €   (vraie : {VRAIS['constante']})")
    for nom, c, vrai in zip(COLONNES, modele.coef_, VRAIS["coefficients"]):
        print(f"{nom:24} {c:8.0f} €   (vrai : {vrai})")
    print(f"R² sur le test : {r2:.2f}   erreur moyenne absolue : {mae:.0f} €")
    neuf = [[50, 3, 2]]
    print(f"50 m², 3e étage, à 2 km du centre : {modele.predict(neuf)[0]:.0f} €")


if __name__ == "__main__":
    main()
