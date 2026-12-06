"""Le piège : le quartet d'Anscombe (1973). Quatre jeux, les mêmes chiffres, quatre histoires."""
from pathlib import Path

import numpy as np

FICHIER = Path(__file__).parent / "donnees" / "anscombe.csv"


def charger():
    """Renvoie une liste de quatre couples (x, y)."""
    d = np.loadtxt(FICHIER, delimiter=",", skiprows=1)
    return [(d[:, i], d[:, 4 + i]) for i in range(4)]


def resume(x, y):
    """Moyennes, droite des moindres carrés et R² d'un jeu."""
    a, b = np.polyfit(x, y, 1)
    r = np.corrcoef(x, y)[0, 1]
    return {"moy_x": x.mean(), "moy_y": y.mean(), "a": a, "b": b, "r2": r * r}


def r2_polynome(x, y, degre):
    """R² d'un polynôme de degré donné, ajusté par les moindres carrés."""
    p = np.polyval(np.polyfit(x, y, degre), x)
    return 1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)


def main():
    jeux = charger()
    print("jeu  moyenne x  moyenne y   droite            R²")
    for n, (x, y) in enumerate(jeux, start=1):
        s = resume(x, y)
        print(f"{n:3}  {s['moy_x']:9.1f}  {s['moy_y']:9.2f}   "
              f"y = {s['b']:.2f} + {s['a']:.3f} x   {s['r2']:.2f}")

    x, y = jeux[0]
    s = resume(x, y)
    residus = y - (s["a"] * x + s["b"])
    print("jeu 1, résidus :", (np.round(residus, 1) + 0.0).tolist())
    x, y = jeux[1]
    print(f"jeu 2, polynôme de degré 2 : R² = {r2_polynome(x, y, 2):.4f}")
    x, y = jeux[2]
    garde = y != y.max()
    s = resume(x[garde], y[garde])
    print(f"jeu 3, sans le point ({x[~garde][0]:.0f}, {y[~garde][0]}) : "
          f"y = {s['b']:.2f} + {s['a']:.3f} x   R² = {s['r2']:.4f}")
    x, y = jeux[3]
    print(f"jeu 4 : {np.sum(x == 8)} points à x = 8, un seul à x = {x.max():.0f}")


if __name__ == "__main__":
    main()
