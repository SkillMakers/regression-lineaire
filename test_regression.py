"""Tests des démonstrations : les chiffres lus dans la vidéo sont vérifiés ici, à la précision affichée."""
import unittest

import numpy as np

import anscombe
import appartements
import exercice1
import freinage
import trois_facons


class Exercice1Test(unittest.TestCase):

    def test_droite_a_la_main(self):
        """Révisions et notes : a = 2,6 et b = 3,2."""
        # GIVEN
        x, y = exercice1.HEURES, exercice1.NOTES
        # WHEN
        a, b = exercice1.droite(x, y)
        # THEN
        self.assertAlmostEqual(a, 2.6)
        self.assertAlmostEqual(b, 3.2)

    def test_residus_de_somme_nulle(self):
        """Les résidus de la droite des moindres carrés ont une somme nulle."""
        # GIVEN
        x, y = exercice1.HEURES, exercice1.NOTES
        a, b = exercice1.droite(x, y)
        # WHEN
        residus = [yi - (a * xi + b) for xi, yi in zip(x, y)]
        # THEN
        self.assertAlmostEqual(sum(residus), 0)
        self.assertEqual([round(r, 1) for r in residus], [0.2, 0.6, -1.0, -0.6, 0.8])

    def test_r2_et_predictions(self):
        """R² = 0,966 ; 12,3 pour 3,5 h ; 24 sur 20 pour 8 h."""
        # GIVEN
        a, b = exercice1.droite(exercice1.HEURES, exercice1.NOTES)
        # WHEN
        r2 = exercice1.r2(exercice1.HEURES, exercice1.NOTES, a, b)
        # THEN
        self.assertAlmostEqual(r2, 0.966, delta=0.0005)
        self.assertAlmostEqual(a * 3.5 + b, 12.3)
        self.assertAlmostEqual(a * 8 + b, 24.0)


class TroisFaconsTest(unittest.TestCase):

    def test_trois_facons_meme_droite(self):
        """Formules, polyfit et scikit-learn donnent la même droite que le calcul à la main."""
        # GIVEN
        attendu = (2.6, 3.2)
        # WHEN
        resultats = [trois_facons.avec_les_formules(), trois_facons.avec_polyfit(),
                     trois_facons.avec_scikit_learn()[:2]]
        # THEN
        for a, b in resultats:
            self.assertAlmostEqual(a, attendu[0])
            self.assertAlmostEqual(b, attendu[1])

    def test_r_au_carre_egal_r2(self):
        """En régression simple, le carré du coefficient de corrélation est le R²."""
        # GIVEN
        r = np.corrcoef(trois_facons.x, trois_facons.y)[0, 1]
        # WHEN
        r2 = trois_facons.avec_scikit_learn()[2]
        # THEN
        self.assertAlmostEqual(r, 0.983, delta=0.0005)
        self.assertAlmostEqual(r * r, r2)


class FreinageTest(unittest.TestCase):

    def test_donnees(self):
        """50 voitures, de 6 à 40 km/h et de 0,6 à 36,6 m ; à 24 km/h, de 6,1 à 16,5 m."""
        # GIVEN / WHEN
        v, d = freinage.charger()
        a24 = d[np.isclose(v, 15 * 1.609344)]
        # THEN
        self.assertEqual(len(v), 50)
        self.assertEqual((round(v.min()), round(v.max())), (6, 40))
        self.assertEqual((round(d.min(), 1), round(d.max(), 1)), (0.6, 36.6))
        self.assertEqual((round(a24.min(), 1), round(a24.max(), 1)), (6.1, 16.5))

    def test_droite(self):
        """0,74 m par km/h, -5,4 m à l'arrêt, R² 0,65, erreur moyenne 3,5 m, 17 m à 30 km/h."""
        # GIVEN
        modele, X, d = freinage.droite()
        # WHEN
        a, b = modele.coef_[0], modele.intercept_
        # THEN
        self.assertAlmostEqual(a, 0.74, delta=0.005)
        self.assertAlmostEqual(b, -5.4, delta=0.05)
        self.assertAlmostEqual(modele.score(X, d), 0.65, delta=0.005)
        erreur = np.abs(d - modele.predict(X)).mean()
        self.assertAlmostEqual(erreur, 3.5, delta=0.05)
        self.assertAlmostEqual(a * 30 + b, 17.0, delta=0.05)

    def test_physique_et_extrapolation(self):
        """Réaction + freinage : 0,84 s de réaction, R² 0,67, erreur 3,4 m ; à 50 km/h, 31,9 m contre 38,3 m."""
        # GIVEN
        droite, _, d = freinage.droite()
        physique, X2, _ = freinage.physique()
        # WHEN
        a, k = physique.coef_
        d50_droite = droite.predict([[50]])[0]
        d50_physique = physique.predict([[50, 50 ** 2]])[0]
        # THEN
        self.assertAlmostEqual(a * 3.6, 0.84, delta=0.005)
        self.assertAlmostEqual(physique.score(X2, d), 0.67, delta=0.005)
        self.assertAlmostEqual(np.abs(d - physique.predict(X2)).mean(), 3.4, delta=0.05)
        self.assertAlmostEqual(d50_droite, 31.9, delta=0.05)
        self.assertAlmostEqual(d50_physique, 38.3, delta=0.05)

    def test_validation_croisee(self):
        """En validation croisée, la droite se trompe de 3,6 m en moyenne, le modèle physique de 3,5 m."""
        # GIVEN
        _, X1, d = freinage.droite()
        _, X2, _ = freinage.physique()
        # WHEN
        e1 = freinage.erreur_validation_croisee(freinage.LinearRegression(), X1, d)
        e2 = freinage.erreur_validation_croisee(
            freinage.LinearRegression(fit_intercept=False), X2, d)
        # THEN
        self.assertAlmostEqual(e1, 3.6, delta=0.05)
        self.assertAlmostEqual(e2, 3.5, delta=0.05)


class AppartementsTest(unittest.TestCase):

    def test_coefficients_retrouves(self):
        """La régression multiple retrouve ~3 049, ~1 488 et ~-8 250 € ; R² 0,98 sur le test.

        Chiffres exacts de la vidéo : ils dépendent du générateur aléatoire de NumPy, donc de la
        version figée dans requirements.txt (numpy 2.5.5).
        """
        # GIVEN
        graine = 0
        # WHEN
        modele, r2, mae, tailles = appartements.entrainer(graine)
        # THEN
        self.assertEqual(tailles, (160, 40))
        np.testing.assert_allclose(modele.coef_, [3049, 1488, -8250], atol=0.5)
        self.assertAlmostEqual(r2, 0.98, delta=0.005)
        self.assertAlmostEqual(mae, 12496, delta=0.5)
        self.assertAlmostEqual(modele.predict([[50, 3, 2]])[0], 180894, delta=0.5)


class AnscombeTest(unittest.TestCase):

    def test_quatre_jeux_memes_chiffres(self):
        """Les quatre jeux : moyennes 9 et 7,50, droite y = 3,00 + 0,500 x, R² 0,67."""
        # GIVEN
        jeux = anscombe.charger()
        # WHEN
        resumes = [anscombe.resume(x, y) for x, y in jeux]
        # THEN
        for s in resumes:
            self.assertAlmostEqual(s["moy_x"], 9)
            self.assertAlmostEqual(s["moy_y"], 7.50, delta=0.005)
            self.assertAlmostEqual(s["b"], 3.00, delta=0.005)
            self.assertAlmostEqual(s["a"], 0.500, delta=0.0005)
            self.assertAlmostEqual(s["r2"], 0.67, delta=0.005)

    def test_jeu2_parabole_et_jeu3_aberrant(self):
        """Jeu 2 : une parabole (R² 1,0000). Jeu 3 : sans un point, droite parfaite de pente 0,345."""
        # GIVEN
        jeux = anscombe.charger()
        x3, y3 = jeux[2]
        garde = y3 != y3.max()
        # WHEN
        r2_parabole = anscombe.r2_polynome(*jeux[1], 2)
        s = anscombe.resume(x3[garde], y3[garde])
        # THEN
        self.assertGreater(r2_parabole, 0.99995)
        self.assertAlmostEqual(s["a"], 0.345, delta=0.0005)
        self.assertGreater(s["r2"], 0.99995)

    def test_jeu4_un_seul_point_fait_la_pente(self):
        """Jeu 4 : dix points à x = 8 ; sans le onzième, la pente n'existe pas."""
        # GIVEN
        x4, _ = anscombe.charger()[3]
        # WHEN
        a_part = x4[x4 != 8]
        # THEN
        self.assertEqual(np.sum(x4 == 8), 10)
        self.assertEqual(a_part.tolist(), [19.0])


if __name__ == "__main__":
    unittest.main()
