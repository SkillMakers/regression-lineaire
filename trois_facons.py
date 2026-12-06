"""La même droite de l'exercice 1, obtenue de trois façons en Python."""
import numpy as np
from sklearn.linear_model import LinearRegression

x = np.array([1, 2, 3, 4, 5])
y = np.array([6, 9, 10, 13, 17])


def avec_les_formules():
    """1. Les formules du cours, écrites avec NumPy."""
    a = np.sum((x - x.mean()) * (y - y.mean())) / np.sum((x - x.mean()) ** 2)
    b = y.mean() - a * x.mean()
    return a, b


def avec_polyfit():
    """2. np.polyfit : un polynôme de degré 1, c'est une droite."""
    a, b = np.polyfit(x, y, 1)
    return a, b


def avec_scikit_learn():
    """3. scikit-learn : X doit être un tableau à deux dimensions."""
    modele = LinearRegression().fit(x.reshape(-1, 1), y)
    return modele.coef_[0], modele.intercept_, modele.score(x.reshape(-1, 1), y)


def main():
    for nom, (a, b) in [("formules", avec_les_formules()),
                        ("polyfit", avec_polyfit())]:
        print(f"{nom:9} a = {a:.2f}   b = {b:.2f}")
    a, b, r2 = avec_scikit_learn()
    print(f"{'sklearn':9} a = {a:.2f}   b = {b:.2f}   R² = {r2:.3f}")
    r = np.corrcoef(x, y)[0, 1]
    print(f"coefficient de corrélation r = {r:.3f}, r² = {r * r:.3f}")


if __name__ == "__main__":
    main()
