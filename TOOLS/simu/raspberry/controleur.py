import numpy as np
import config as P
from esp32.regulation import Consignes
from raspberry.angles import angle_normalise
from raspberry.obstacles import DetecteurObstaclesOptique
from raspberry.vision import DetecteurCibleVision

# Etats du guidage
ETAT_POURSUITE = "POURSUITE"              # cible vue : on la suit
ETAT_BALAYAGE = "BALAYAGE"                # cible perdue : rotation lente pour la retrouver
ETAT_ESQUIVE = "ESQUIVE"                  # obstacle imminent : degagement prioritaire
ETAT_CONSIGNES_FIXES = "CONSIGNES_FIXES"  # mode manuel [M] : la vision n'agit pas sur les consignes


class ControleurRaie:
    """Guidage (Raspberry) : la vision fixe les consignes envoyees a l'ESP32 (25 Hz).

    La regulation (PID, mixage, securite fuite) est cote ESP32 : voir esp32/regulation.py.
    """

    def __init__(self):
        self.vision = DetecteurCibleVision()
        self.obstacles = DetecteurObstaclesOptique()
        self.consignes = Consignes()
        self.mode_vision = True
        self.etat = ETAT_POURSUITE

    def reset(self):
        self.vision.reset()
        self.obstacles.reset()
        self.consignes = Consignes()
        self.mode_vision = True
        self.etat = ETAT_POURSUITE

    def maj_guidage(self, frame_bgr, capteurs, dt):
        """Met a jour les consignes de cap, profondeur et vitesse depuis la camera. Retourne l'image annotee."""
        obs = self.vision.analyser(frame_bgr, dt=dt)
        alerte = self.obstacles.analyser(
            frame_bgr, obs.frame_annotee, dt, boites_exclues=self.vision.boites_a_exclure()
        )

        if not self.mode_vision:
            self.etat = ETAT_CONSIGNES_FIXES
            return obs.frame_annotee

        cons = self.consignes

        # 1. Securite collision prioritaire : esquive laterale + prise d'altitude
        if alerte.danger and capteurs["vx"] > P.OBSTACLE_VITESSE_MIN_MS:
            self.etat = ETAT_ESQUIVE
            cons.cap = angle_normalise(capteurs["yaw"] - P.OBSTACLE_ESQUIVE_CAP_RAD * alerte.direction_esquive)
            cons.profondeur = float(np.clip(
                capteurs["profondeur"] - P.OBSTACLE_ESQUIVE_PROF_M,
                P.PROFONDEUR_CIBLE_MIN_M, P.PROFONDEUR_BASSIN_M - P.MARGE_FOND_M
            ))
            cons.vitesse = P.OBSTACLE_VITESSE_ESQUIVE_MS
            return obs.frame_annotee

        # 2. Guidage normal : suivi de cible ou balayage circulaire
        if obs.trouvee:
            self.etat = ETAT_POURSUITE

            # On vise ou sera la cible dans ~0.2 s (erreur + vitesse apparente)
            err_x_pred = obs.err_x + P.GAIN_PREDICTION_VISION * obs.vx_norm
            err_y_pred = obs.err_y + P.GAIN_PREDICTION_VISION * obs.vy_norm

            cons.cap = angle_normalise(capteurs["yaw"] - P.GAIN_CAP_VISION * err_x_pred)
            cons.profondeur = float(np.clip(
                capteurs["profondeur"] + P.GAIN_PROF_VISION * err_y_pred,
                P.PROFONDEUR_CIBLE_MIN_M, P.PROFONDEUR_BASSIN_M - P.MARGE_FOND_M
            ))

            # Ralentit si la cible est proche ou approche vite, accelere si elle s'eloigne
            if obs.ratio_aire > P.VISION_RATIO_AIRE_PROCHE or obs.taux_aire > P.SEUIL_TAUX_AIRE:
                cons.vitesse = P.VITESSE_PROCHE_MS
            elif obs.taux_aire < -P.SEUIL_TAUX_AIRE:
                cons.vitesse = P.VITESSE_RAPIDE_MS
            else:
                cons.vitesse = P.VITESSE_POURSUITE_MS
        else:
            self.etat = ETAT_BALAYAGE
            cons.cap = angle_normalise(cons.cap + P.VITESSE_ROT_BALAYAGE_RADS * dt)
            cons.vitesse = P.VITESSE_BALAYAGE_MS

        return obs.frame_annotee