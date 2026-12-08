import json
import math
import unittest
from pathlib import Path
import cv2
import numpy as np
import config as P
from raspberry.vision import DetecteurCibleVision, Boite, ULTRALYTICS_DISPO, RACINE_SIMU
from raspberry.slam import SlamVisuelInertiel
from tests.outils_vision import rejouer, CHEMIN_REFERENCE

POIDS_PRESENTS = ULTRALYTICS_DISPO and (RACINE_SIMU / P.CHEMIN_POIDS_YOLO).exists()


class TestBoite(unittest.TestCase):
    def test_depuis_coins(self):
        b = Boite.depuis_coins(10, 20, 50, 100, 0.9, "sar")
        self.assertEqual((b.x, b.y, b.largeur, b.hauteur), (10.0, 20.0, 40.0, 80.0))
        self.assertEqual((b.cx, b.cy, b.aire), (30.0, 60.0, 3200.0))
        self.assertEqual(b.rect(), (10.0, 20.0, 40.0, 80.0))

    def test_aire_minimale_de_un_pixel(self):
        self.assertEqual(Boite.depuis_coins(5, 5, 5, 5, 0.5, "x").aire, 1.0)


class TestHsvSynthetique(unittest.TestCase):
    """Repli HSV sur une image synthetique : tache orange sur fond bleu."""

    def detecteur(self):
        return DetecteurCibleVision("inexistant.pt")

    def image(self, x, y, cote=60):
        img = np.full((360, 640, 3), (120, 60, 20), np.uint8)       # fond bleu (BGR)
        img[y:y + cote, x:x + cote] = (0, 128, 255)                  # orange
        return img

    def test_cible_a_droite_et_en_bas(self):
        obs = self.detecteur().analyser(self.image(500, 250))
        self.assertTrue(obs.trouvee)
        self.assertGreater(obs.err_x, 0.4)
        self.assertGreater(obs.err_y, 0.2)
        self.assertAlmostEqual(obs.ratio_aire, 60 * 60 / (640 * 360), delta=0.002)

    def test_cible_a_gauche(self):
        self.assertLess(self.detecteur().analyser(self.image(20, 150)).err_x, -0.6)

    def test_aucune_cible(self):
        obs = self.detecteur().analyser(np.full((360, 640, 3), (120, 60, 20), np.uint8))
        self.assertFalse(obs.trouvee)
        self.assertEqual((obs.err_x, obs.err_y, obs.ratio_aire), (0.0, 0.0, 0.0))

    def test_boite_exclue_pour_le_slam(self):
        det = self.detecteur()
        det.analyser(self.image(300, 150))
        self.assertEqual(len(det.boites_a_exclure()), 1)
        x, y, w, h = det.boites_a_exclure()[0]
        self.assertTrue(x < 300 and y < 150 and x + w > 360 and y + h > 210)   # boite elargie


class TestSlamUnitaire(unittest.TestCase):
    def capteurs(self, yaw, vx):
        return {"yaw": yaw, "profondeur": 1.5, "vx": vx, "roll": 0.0, "pitch": 0.0, "humidite": 45.0}

    def test_odometrie_seule_sans_texture(self):
        # Image uniforme : aucun point d'interet, la position vient de l'odometrie (vx * dt dans le cap)
        noire = np.zeros((360, 640, 3), np.uint8)
        for yaw, attendu in ((0.0, (1.0, 0.0)), (math.pi / 2, (0.0, 1.0))):
            slam = SlamVisuelInertiel()
            for _ in range(10):
                pos, _ = slam.maj(noire, self.capteurs(yaw, 1.0), dt=0.1)
            np.testing.assert_allclose(pos, attendu, atol=1e-6)

    def test_reset(self):
        slam = SlamVisuelInertiel()
        slam.maj(np.zeros((360, 640, 3), np.uint8), self.capteurs(0.0, 1.0), dt=0.1)
        slam.reset()
        np.testing.assert_array_equal(slam.pos_est, [0.0, 0.0])

    def test_points_dans_une_boite_exclue_sont_retires(self):
        uv = np.array([[100.0, 100.0], [300.0, 200.0], [320.0, 200.0]])
        masque = np.full((360, 640), 255, np.uint8)
        garde_kf, garde_cur = SlamVisuelInertiel._filtrer_points(uv, uv, masque, 640, 360, [(290.0, 190.0, 20.0, 20.0)])
        np.testing.assert_array_equal(garde_cur, [[100.0, 100.0]])     # les deux autres sont dans boite + marge
        self.assertEqual(len(garde_kf), 1)

    def test_points_dans_l_eau_vide_sont_retires(self):
        uv = np.array([[100.0, 100.0], [300.0, 200.0]])
        masque = np.full((360, 640), 255, np.uint8)
        masque[200, 300] = 0
        _, garde_cur = SlamVisuelInertiel._filtrer_points(uv, uv, masque, 640, 360, [])
        np.testing.assert_array_equal(garde_cur, [[100.0, 100.0]])


class TestNonRegression(unittest.TestCase):
    """Rejeu de 20 images simulees (tests/donnees) : le resultat doit rester celui de reference.

    Apres un changement VOULU de la vision ou du SLAM : python tests/generer_reference_vision.py
    """

    @classmethod
    def setUpClass(cls):
        cls.reference = json.loads(CHEMIN_REFERENCE.read_text())

    def comparer(self, mode, chemin_poids):
        courant = rejouer(chemin_poids)
        ref = self.reference[mode]
        self.assertEqual(len(courant), len(ref))
        self.assertEqual([c["cible"] for c in courant], [r["cible"] for r in ref], "images avec cible")
        for i, (c, r) in enumerate(zip(courant, ref)):
            with self.subTest(image=i):
                np.testing.assert_allclose(c["pos"], r["pos"], atol=0.05)
                self.assertAlmostEqual(c["consigne_cap"], r["consigne_cap"], delta=0.02)
                if r["centre"] is not None:
                    np.testing.assert_allclose(c["centre"], r["centre"], atol=3.0)

    def test_repli_hsv(self):
        self.comparer("hsv", "inexistant.pt")

    @unittest.skipUnless(POIDS_PRESENTS, "ultralytics ou poids YOLO absents")
    def test_yolo(self):
        self.comparer("yolo", P.CHEMIN_POIDS_YOLO)


if __name__ == "__main__":
    unittest.main()
