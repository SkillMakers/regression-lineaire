"""Exercice 1 : la droite des moindres carrés calculée à la main, sans bibliothèque.

Énoncé : cinq étudiants, heures de révision (x) et note sur 20 (y).
Données d'énoncé, inventées pour que le calcul se fasse de tête.
"""

HEURES = [1, 2, 3, 4, 5]
NOTES = [6, 9, 10, 13, 17]


def moyenne(valeurs):
    return sum(valeurs) / len(valeurs)


def droite(x, y):
    """Renvoie (a, b) de la droite y = a x + b qui minimise la somme des carrés des résidus.

    a = somme des (x - x̄)(y - ȳ) / somme des (x - x̄)², puis b = ȳ - a x̄.
    """
    mx, my = moyenne(x), moyenne(y)
    sxy = sum((xi - mx) * (yi - my) for xi, yi in zip(x, y))
    sxx = sum((xi - mx) ** 2 for xi in x)
    a = sxy / sxx
    return a, my - a * mx


def r2(x, y, a, b):
    """R² = 1 - (somme des carrés des résidus) / (somme des carrés des écarts à la moyenne)."""
    my = moyenne(y)
    sce = sum((yi - (a * xi + b)) ** 2 for xi, yi in zip(x, y))
    sct = sum((yi - my) ** 2 for yi in y)
    return 1 - sce / sct


def main():
    mx, my = moyenne(HEURES), moyenne(NOTES)
    print(f"moyennes : x̄ = {mx:g}   ȳ = {my:g}")
    print(" x   y   x-x̄  y-ȳ  (x-x̄)(y-ȳ)  (x-x̄)²")
    for x, y in zip(HEURES, NOTES):
        dx, dy = x - mx, y - my
        print(f"{x:2} {y:3}  {dx:4g} {dy:4g}  {dx * dy + 0:10g}  {dx * dx:6g}")
    sxy = sum((x - mx) * (y - my) for x, y in zip(HEURES, NOTES))
    sxx = sum((x - mx) ** 2 for x in HEURES)
    a, b = droite(HEURES, NOTES)
    print(f"a = {sxy:g} / {sxx:g} = {a:g}")
    print(f"b = {my:g} - {a:g} × {mx:g} = {b:g}")
    print(f"droite : note = {a:g} × heures + {b:g}")
    print("résidus (réel - prédit) :",
          [round(y - (a * x + b), 1) for x, y in zip(HEURES, NOTES)])
    print(f"R² = {r2(HEURES, NOTES, a, b):.3f}")
    print(f"prédiction pour 3,5 h : {a * 3.5 + b:.1f}")
    print(f"prédiction pour 8 h : {a * 8 + b:.1f} sur 20")


if __name__ == "__main__":
    main()
