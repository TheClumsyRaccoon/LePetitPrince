import math
import unittest
from esp32.pid import Pid, pid_init, pid_reset, pid_calculer, angle_normalise, borner


def creer(kp=1.0, ki=0.0, kd=0.0, bas=-1.0, haut=1.0, tau_d=0.0, angulaire=False):
    pid = Pid()
    pid_init(pid, kp, ki, kd, bas, haut, tau_d, angulaire)
    return pid


class TestAngle(unittest.TestCase):
    def test_reste_dans_intervalle(self):
        for a in (-10.0, -3.5, -math.pi, 0.0, 0.1, math.pi, 3.5, 7.0, 100.0):
            n = angle_normalise(a)
            self.assertTrue(-math.pi <= n < math.pi, a)
            self.assertAlmostEqual(math.cos(n), math.cos(a), places=9)
            self.assertAlmostEqual(math.sin(n), math.sin(a), places=9)

    def test_chemin_le_plus_court(self):
        # de -170 deg a +170 deg : 20 deg dans le sens negatif, pas 340 deg
        self.assertAlmostEqual(angle_normalise(math.radians(170 - (-170))), math.radians(-20), places=9)


class TestProportionnelEtBornes(unittest.TestCase):
    def test_proportionnel_pur(self):
        self.assertAlmostEqual(pid_calculer(creer(kp=2.0), 0.3, 0.0, 0.01), 0.6)

    def test_sortie_bornee(self):
        pid = creer(kp=10.0)
        self.assertEqual(pid_calculer(pid, 1.0, 0.0, 0.01), 1.0)
        self.assertEqual(pid_calculer(pid, -1.0, 0.0, 0.01), -1.0)

    def test_dt_nul_ne_calcule_rien(self):
        self.assertEqual(pid_calculer(creer(), 1.0, 0.0, 0.0), 0.0)

    def test_borner(self):
        self.assertEqual(borner(5, 0, 1), 1)
        self.assertEqual(borner(-5, 0, 1), 0)
        self.assertEqual(borner(0.5, 0, 1), 0.5)


class TestAntiWindup(unittest.TestCase):
    def test_integrale_ne_depasse_pas_la_sortie(self):
        pid = creer(kp=0.0, ki=2.0)
        for _ in range(2000):                     # erreur constante pendant 20 s : sature
            pid_calculer(pid, 1.0, 0.0, 0.01)
        self.assertLessEqual(pid.ki * pid.integrale, pid.sortie_max + 1e-9)

    def test_sortie_quitte_la_saturation_vite(self):
        # Sans anti-windup, l'integrale cumulee garderait la sortie a +1 longtemps apres le changement de signe
        pid = creer(kp=0.0, ki=2.0)
        for _ in range(2000):
            pid_calculer(pid, 1.0, 0.0, 0.01)
        sortie = 1.0
        for pas in range(100):                    # 1 s d'erreur negative
            sortie = pid_calculer(pid, -1.0, 0.0, 0.01)
            if sortie < 0.0:
                break
        self.assertLess(pas, 60)

    def test_reset_remet_a_zero(self):
        pid = creer(ki=1.0)
        pid_calculer(pid, 1.0, 0.0, 0.01)
        pid_reset(pid)
        self.assertEqual((pid.integrale, pid.derivee, pid.initialise), (0.0, 0.0, False))


class TestTermeDerive(unittest.TestCase):
    def test_pas_de_coup_de_derivee_sur_changement_de_consigne(self):
        # Mesure constante, erreur qui saute (consigne changee) : seul P agit
        pid = creer(kp=0.5, kd=5.0)
        pid_calculer(pid, 0.0, 1.0, 0.01)
        self.assertAlmostEqual(pid_calculer(pid, 1.0, 1.0, 0.01), 0.5)

    def test_pas_de_pic_au_premier_appel(self):
        pid = creer(kp=0.0, kd=1.0)
        self.assertEqual(pid_calculer(pid, 0.0, 123.0, 0.01), 0.0)

    def test_derivee_de_la_mesure_en_regime_etabli(self):
        # Mesure qui monte de 2 unites/s : D = -kd * 2 (le PID freine ce qui monte)
        pid = creer(kp=0.0, kd=0.1, bas=-10.0, haut=10.0, tau_d=0.05)
        sortie = 0.0
        for i in range(300):
            sortie = pid_calculer(pid, 0.0, 2.0 * i * 0.01, 0.01)
        self.assertAlmostEqual(sortie, -0.2, places=3)

    def test_filtre_passe_bas_attenue_une_impulsion_de_bruit(self):
        brut = creer(kp=0.0, kd=1.0, bas=-1e6, haut=1e6, tau_d=0.0)
        filtre = creer(kp=0.0, kd=1.0, bas=-1e6, haut=1e6, tau_d=0.05)
        for pid in (brut, filtre):
            pid_calculer(pid, 0.0, 0.0, 0.01)
        d_brut = pid_calculer(brut, 0.0, 0.01, 0.01)       # saut de 0.01 en un pas
        d_filtre = pid_calculer(filtre, 0.0, 0.01, 0.01)
        self.assertAlmostEqual(d_brut, -1.0)
        self.assertAlmostEqual(d_filtre, d_brut * 0.01 / (0.05 + 0.01))

    def test_mesure_angulaire_traverse_pi(self):
        # Le cap passe de +3.10 a -3.10 rad : variation reelle +0.083 rad, pas -6.2
        pid = creer(kp=0.0, kd=1.0, bas=-1e6, haut=1e6, angulaire=True)
        pid_calculer(pid, 0.0, 3.10, 0.01)
        self.assertAlmostEqual(pid_calculer(pid, 0.0, -3.10, 0.01), -(2 * math.pi - 6.2) / 0.01, places=6)

    def test_mesure_non_angulaire_ne_replie_pas(self):
        pid = creer(kp=0.0, kd=1.0, bas=-1e6, haut=1e6, angulaire=False)
        pid_calculer(pid, 0.0, 3.10, 0.01)
        self.assertAlmostEqual(pid_calculer(pid, 0.0, -3.10, 0.01), 6.2 / 0.01, places=6)


if __name__ == "__main__":
    unittest.main()
