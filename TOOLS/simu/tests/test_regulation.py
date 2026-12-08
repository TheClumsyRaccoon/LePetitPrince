import math
import unittest
import numpy as np
import config as P
from sim.physique import Modele6DDL
from sim.capteurs import Capteurs
from esp32.regulation import (
    Regulation, Consignes, Commandes, regulation_init, regulation_calculer,
    mixage_actionneurs, commandes_securite_fuite,
)

CAP_CIBLE_DEG, PROF_CIBLE_M, VITESSE_CIBLE_MS = 60.0, 2.5, 0.6


def boucle_fermee(duree_s, bruites, humidite=lambda t: 45.0):
    """Regulation + physique (100 Hz controle, 200 Hz physique) ; retourne l'historique."""
    sim = Modele6DDL()
    capteurs = Capteurs(sim)
    reg = Regulation()
    regulation_init(reg)
    consignes = Consignes()
    consignes.cap = math.radians(CAP_CIBLE_DEG)
    consignes.profondeur = PROF_CIBLE_M
    consignes.vitesse = VITESSE_CIBLE_MS
    cmd = Commandes()

    hist = {"cap_deg": [], "prof": [], "vx": [], "moteur_g": [], "moteur_d": []}
    for i in range(int(duree_s / 0.01)):
        regulation_calculer(reg, consignes, capteurs.lire(0.01, bruites, humidite(i * 0.01)), 0.01, cmd)
        for _ in range(2):
            sim.step(cmd.moteur_g, cmd.moteur_d, cmd.elevon_g, cmd.elevon_d, cmd.ballast_ml, 0.005)
        hist["cap_deg"].append(math.degrees(sim.att[2]))
        hist["prof"].append(sim.profondeur)
        hist["vx"].append(sim.vel_body[0])
        hist["moteur_g"].append(cmd.moteur_g)
        hist["moteur_d"].append(cmd.moteur_d)
    return {k: np.array(v) for k, v in hist.items()}


class TestBoucleFermee(unittest.TestCase):
    def test_capteurs_ideaux(self):
        h = boucle_fermee(10.5, bruites=False)
        self.assertLess(abs(h["cap_deg"][-1] - CAP_CIBLE_DEG), 3.0)
        self.assertLess(abs(h["prof"][-1] - PROF_CIBLE_M), 0.15)
        self.assertLess(abs(h["vx"][-1] - VITESSE_CIBLE_MS), 0.08)

    def test_capteurs_bruites(self):
        np.random.seed(0)
        h = boucle_fermee(15.0, bruites=True)
        regime = slice(800, 1400)                       # 8 s a 14 s
        self.assertLess(np.abs(np.diff(h["moteur_g"][regime])).mean(), 0.15)   # pas de tremblement
        self.assertLess(np.std(h["cap_deg"][regime]), 1.0)
        self.assertLess(abs(np.mean(h["cap_deg"][regime]) - CAP_CIBLE_DEG), 3.0)
        self.assertLess(abs(np.mean(h["prof"][regime]) - PROF_CIBLE_M), 0.15)
        self.assertLess(abs(np.mean(h["vx"][regime]) - VITESSE_CIBLE_MS), 0.1)

    def test_fuite_coupe_les_propulseurs(self):
        h = boucle_fermee(12.0, bruites=False, humidite=lambda t: 85.0 if t >= 11.0 else 45.0)
        self.assertGreater(np.abs(h["moteur_g"][:1000]).max(), 0.3)    # avant la fuite : ils poussent
        self.assertEqual((h["moteur_g"][-1], h["moteur_d"][-1]), (0.0, 0.0))


class TestMixage(unittest.TestCase):
    def test_poussee_differentielle(self):
        cmd = Commandes()
        mixage_actionneurs(0.3, 0.2, 0.0, 0.0, cmd)
        self.assertAlmostEqual(cmd.moteur_g, 0.5)
        self.assertAlmostEqual(cmd.moteur_d, 0.1)

    def test_propulseurs_satures(self):
        cmd = Commandes()
        mixage_actionneurs(0.9, 0.8, 0.0, 0.0, cmd)
        self.assertEqual(cmd.moteur_g, 1.0)
        mixage_actionneurs(-0.9, -0.8, 0.0, 0.0, cmd)
        self.assertEqual(cmd.moteur_g, -1.0)

    def test_ballast_neutre_puis_borne(self):
        cmd = Commandes()
        mixage_actionneurs(0.0, 0.0, 0.0, 0.0, cmd)
        self.assertEqual(cmd.ballast_ml, P.BALLAST_NEUTRE_ML)
        mixage_actionneurs(0.0, 0.0, 5.0, 0.0, cmd)
        self.assertEqual(cmd.ballast_ml, P.BALLAST_CAPACITE_ML)
        mixage_actionneurs(0.0, 0.0, -5.0, 0.0, cmd)
        self.assertEqual(cmd.ballast_ml, 0.0)

    def test_plonger_baisse_le_nez(self):
        cmd = Commandes()
        mixage_actionneurs(0.0, 0.0, 0.5, 0.0, cmd)
        self.assertLess(cmd.elevon_g, 0.0)
        self.assertEqual(cmd.elevon_g, cmd.elevon_d)

    def test_roulis_differentiel_sur_les_elevons(self):
        cmd = Commandes()
        mixage_actionneurs(0.0, 0.0, 0.0, 0.1, cmd)
        self.assertAlmostEqual(cmd.elevon_g - cmd.elevon_d, 0.2)


class TestSecurites(unittest.TestCase):
    def test_commandes_de_fuite(self):
        cmd = Commandes()
        commandes_securite_fuite(cmd)
        self.assertEqual((cmd.moteur_g, cmd.moteur_d, cmd.ballast_ml), (0.0, 0.0, 0.0))
        self.assertEqual((cmd.elevon_g, cmd.elevon_d), (P.ELEVONS_FUITE_CMD, P.ELEVONS_FUITE_CMD))

    def test_seuil_de_fuite(self):
        reg = Regulation()
        regulation_init(reg)
        cons = Consignes()
        cons.vitesse = 0.6
        mesures = {"roll": 0.0, "yaw": 0.0, "profondeur": 1.5, "vx": 0.0}
        cmd = Commandes()
        regulation_calculer(reg, cons, dict(mesures, humidite=P.SEUIL_FUITE_HR - 1.0), 0.01, cmd)
        self.assertGreater(cmd.moteur_g, 0.0)
        regulation_calculer(reg, cons, dict(mesures, humidite=P.SEUIL_FUITE_HR + 1.0), 0.01, cmd)
        self.assertEqual(cmd.moteur_g, 0.0)

    def test_cap_prend_le_chemin_le_plus_court(self):
        # Consigne +170 deg, cap mesure -170 deg : virer de 20 deg a gauche (u_cap < 0), pas de 340 deg
        reg = Regulation()
        regulation_init(reg)
        cons = Consignes()
        cons.vitesse = 0.0
        cons.cap = math.radians(170.0)
        cmd = Commandes()
        regulation_calculer(reg, cons, {"roll": 0.0, "yaw": math.radians(-170.0), "profondeur": 1.8,
                                        "vx": 0.0, "humidite": 45.0}, 0.01, cmd)
        self.assertLess(cmd.moteur_g, cmd.moteur_d)


if __name__ == "__main__":
    unittest.main()
