import unittest
import numpy as np
import config as P
from sim.physique import Modele6DDL


class TestPhysique(unittest.TestCase):
    def test_equilibre_statique(self):
        sim = Modele6DDL()
        for _ in range(1000):
            sim.step(0.0, 0.0, 0.0, 0.0, P.BALLAST_NEUTRE_ML, P.DT_PHYSIQUE_S)
        self.assertAlmostEqual(sim.profondeur, -P.POSITION_DEPART_M[2], delta=1e-3)
        self.assertLess(np.linalg.norm(sim.vel_body), 1e-4)

    def test_flottabilite_ballast(self):
        sim = Modele6DDL()
        for _ in range(2000):                      # ballast plein (+50 g) : plonge
            sim.step(0.0, 0.0, 0.0, 0.0, 100.0, P.DT_PHYSIQUE_S)
        self.assertGreater(sim.profondeur, 2.0)
        for _ in range(6000):                      # ballast vide (-50 g) : remonte
            sim.step(0.0, 0.0, 0.0, 0.0, 0.0, P.DT_PHYSIQUE_S)
        self.assertLess(sim.profondeur, 1.0)

    def test_rappel_pendulaire_passif(self):
        sim = Modele6DDL()
        sim.att[0] = np.radians(30.0)
        for _ in range(2000):
            sim.step(0.0, 0.0, 0.0, 0.0, P.BALLAST_NEUTRE_ML, P.DT_PHYSIQUE_S)
        self.assertLess(abs(sim.att[0]), np.radians(2.0))

    def test_vitesse_de_croisiere(self):
        sim = Modele6DDL()
        for _ in range(2000):                      # pleine poussee avant pendant 10 s
            sim.step(1.0, 1.0, 0.0, 0.0, P.BALLAST_NEUTRE_ML, P.DT_PHYSIQUE_S)
        v_theorique = np.sqrt(2.0 * P.POUSSEE_MAX_AVANT_N / P.TRAINEE_LINEAIRE[0])
        self.assertAlmostEqual(sim.vel_body[0], v_theorique, delta=0.02 * v_theorique)


if __name__ == "__main__":
    unittest.main()
