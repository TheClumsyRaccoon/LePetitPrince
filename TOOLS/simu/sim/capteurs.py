import numpy as np
import config as P


class Capteurs:
    """Mesures IMU + profondimetre + humidite construites a partir de l'etat vrai du modele.

    C'est la seule porte de sortie de la verite terrain vers le controleur et le SLAM.
    """

    def __init__(self, modele):
        self.modele = modele
        self.reset()

    def reset(self):
        # Biais lent (marche aleatoire) du magnetometre et de la vitesse estimee
        self.biais_yaw = 0.0
        self.biais_vx = 0.0

    def lire(self, dt, bruites, humidite):
        """Retourne roll, pitch, yaw, profondeur, vx, omega, humidite (tous mesures)."""
        if bruites:
            mesures = self._mesures_bruitees(dt)
        else:
            m = self.modele
            mesures = {
                "roll": float(m.att[0]),
                "pitch": float(m.att[1]),
                "yaw": float(m.att[2]),
                "profondeur": float(m.profondeur),
                "vx": float(m.vel_body[0]),
                "omega": m.omega.copy(),
            }
        mesures["humidite"] = humidite
        return mesures

    def _mesures_bruitees(self, dt):
        """Bruit blanc + biais progressif. L'ordre des tirages aleatoires est fixe (reproductibilite)."""
        racine_dt = np.sqrt(max(1e-4, float(dt)))
        self.biais_yaw = float(np.clip(
            self.biais_yaw + np.random.normal(0.0, 0.15 * P.BRUIT_YAW_RAD * racine_dt),
            -np.radians(4.0), np.radians(4.0)
        ))
        self.biais_vx = float(np.clip(
            self.biais_vx + np.random.normal(0.0, 0.25 * P.BRUIT_VITESSE_MS * racine_dt),
            -P.BIAIS_VITESSE_MAX_MS, P.BIAIS_VITESSE_MAX_MS
        ))

        m = self.modele
        roll, pitch, yaw = m.att
        yaw_bruite = (yaw + self.biais_yaw + np.random.normal(0.0, P.BRUIT_YAW_RAD) + np.pi) % (2.0 * np.pi) - np.pi
        return {
            "roll": float(roll + np.random.normal(0.0, P.BRUIT_ROLL_PITCH_RAD)),
            "pitch": float(pitch + np.random.normal(0.0, P.BRUIT_ROLL_PITCH_RAD)),
            "yaw": float(yaw_bruite),
            "profondeur": float(max(0.0, m.profondeur + np.random.normal(0.0, P.BRUIT_PROFONDEUR_M))),
            "vx": float(m.vel_body[0] + self.biais_vx + np.random.normal(0.0, P.BRUIT_VITESSE_MS)),
            "omega": m.omega + np.random.normal(0.0, P.BRUIT_GYRO_RADS, size=3),
        }
