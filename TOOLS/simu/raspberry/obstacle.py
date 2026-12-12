from dataclasses import dataclass
import cv2
import numpy as np
import config as P


@dataclass
class AlerteObstacle:
    """Resultat de la detection d'obstacle devant le robot."""
    danger: bool
    divergence: float           # vitesse a laquelle le decor grossit devant nous (1/s)
    direction_esquive: float    # -1.0 = tourner a gauche, +1.0 = tourner a droite


class DetecteurObstaclesOptique:
    """Detecte un obstacle droit devant en regardant si les points de l'image s'ecartent vite."""

    def __init__(self, seuil_divergence=P.OBSTACLE_SEUIL_DIV_S):
        self.seuil_divergence = seuil_divergence
        self.gris_prec = None
        self.pts_prec = None
        self.div_lisse = 0.0
        self.direction_esquive = 0.0

    def reset(self):
        self.gris_prec = None
        self.pts_prec = None
        self.div_lisse = 0.0
        self.direction_esquive = 0.0

    def analyser(self, frame_bgr, frame_out, dt, boites_exclues=None):
        gris = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        h, w = gris.shape[:2]
        dt_s = max(1e-3, float(dt))

        # Zone centrale devant le robot (on ignore la surface en haut et le fond marin tout en bas)
        x1, x2 = int(w * 0.22), int(w * 0.78)
        y1, y2 = int(h * 0.20), int(h * 0.72)
        centre_g = np.array([w * 0.36, h * 0.46], dtype=np.float32)
        centre_d = np.array([w * 0.64, h * 0.46], dtype=np.float32)

        div_inst = 0.0
        div_g, div_d = 0.0, 0.0

        if self.gris_prec is not None and self.pts_prec is not None and len(self.pts_prec) >= 10:
            pts_cur, statut, _ = cv2.calcOpticalFlowPyrLK(
                self.gris_prec, gris, self.pts_prec, None, winSize=(21, 21), maxLevel=3
            )
            ok = (statut.flatten() == 1)
            if np.sum(ok) >= 10:
                p0 = self.pts_prec[ok].reshape(-1, 2)
                p1 = pts_cur[ok].reshape(-1, 2)

                # On ignore les points qui sont sur un poisson (sinon on esquive notre cible)
                garder = np.ones(len(p1), dtype=bool)
                for bx, by, bbw, bbh in boites_exclues or []:
                    garder &= ~(
                        (p1[:, 0] >= bx - 15) & (p1[:, 0] <= bx + bbw + 15)
                        & (p1[:, 1] >= by - 15) & (p1[:, 1] <= by + bbh + 15)
                    )

                p0 = p0[garder]
                p1 = p1[garder]

                if len(p1) >= 8:
                    masque_g = p0[:, 0] < (w * 0.5)
                    masque_d = ~masque_g

                    # Si les points s'eloignent du centre (r1 > r0), c'est qu'on se rapproche de l'obstacle
                    if np.sum(masque_g) >= 4:
                        r0_g = np.linalg.norm(p0[masque_g] - centre_g, axis=1)
                        r1_g = np.linalg.norm(p1[masque_g] - centre_g, axis=1)
                        val_g = r0_g > 12.0
                        if np.any(val_g):
                            div_g = float(np.median((r1_g[val_g] - r0_g[val_g]) / r0_g[val_g])) / dt_s

                    if np.sum(masque_d) >= 4:
                        r0_d = np.linalg.norm(p0[masque_d] - centre_d, axis=1)
                        r1_d = np.linalg.norm(p1[masque_d] - centre_d, axis=1)
                        val_d = r0_d > 12.0
                        if np.any(val_d):
                            div_d = float(np.median((r1_d[val_d] - r0_d[val_d]) / r0_d[val_d])) / dt_s

                    div_inst = max(0.0, 0.5 * (div_g + div_d), 0.75 * max(div_g, div_d))

        self.div_lisse = 0.65 * self.div_lisse + 0.35 * div_inst
        danger = self.div_lisse > self.seuil_divergence

        if danger:
            # On tourne du cote ou l'obstacle est le plus loin (la ou ca grossit le moins)
            if abs(div_g - div_d) > 0.08:
                self.direction_esquive = 1.0 if div_g > div_d else -1.0
            elif self.direction_esquive == 0.0:
                self.direction_esquive = 1.0

            ttc = 1.0 / max(self.div_lisse, 1e-3)
            cote_txt = "DROITE" if self.direction_esquive > 0 else "GAUCHE"
            cv2.rectangle(frame_out, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.putText(
                frame_out,
                f"ALERTE OBSTACLE (TTC={ttc:.1f}s) -> ESQUIVE {cote_txt}",
                (x1, max(45, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (0, 0, 255),
                2,
            )
        else:
            self.direction_esquive = 0.0

        # Nouveaux points a suivre pour la prochaine image (hors poissons)
        masque_roi = np.zeros_like(gris)
        masque_roi[y1:y2, x1:x2] = 255
        for bx, by, bbw, bbh in boites_exclues or []:
            bx1, by1 = max(0, int(bx - 15)), max(0, int(by - 15))
            bx2, by2 = min(w, int(bx + bbw + 15)), min(h, int(by + bbh + 15))
            masque_roi[by1:by2, bx1:bx2] = 0

        self.pts_prec = cv2.goodFeaturesToTrack(
            gris, maxCorners=80, qualityLevel=0.01, minDistance=14, mask=masque_roi
        )
        self.gris_prec = gris
        return AlerteObstacle(danger, self.div_lisse, self.direction_esquive)