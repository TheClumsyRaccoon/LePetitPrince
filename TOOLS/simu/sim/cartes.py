from collections import deque
import cv2
import numpy as np

TRAJECTOIRE_MAX_PTS = 1500


class CarteTrajectoire:
    """Carte 2D vue de dessus : trajectoire, zone parcourue et cap. Affichage uniquement.

    Sert pour la position reelle (verite terrain) comme pour la position estimee par le SLAM.
    """

    def __init__(self, taille_px, emprise_m, couleur):
        self.taille_px = taille_px
        self.echelle_px_m = taille_px / emprise_m
        self.couleur = couleur
        self.trajectoire = deque(maxlen=TRAJECTOIRE_MAX_PTS)
        self.zone_parcourue = np.zeros((taille_px, taille_px), dtype=np.uint8)

    def reset(self):
        self.trajectoire.clear()
        self.zone_parcourue.fill(0)

    def _monde_vers_px(self, x, y):
        u = int(self.taille_px * 0.5 + x * self.echelle_px_m)
        v = int(self.taille_px * 0.5 - y * self.echelle_px_m)
        return (
            int(np.clip(u, 0, self.taille_px - 1)),
            int(np.clip(v, 0, self.taille_px - 1)),
        )

    def ajouter(self, pos_xy):
        pos_xy = np.array(pos_xy[:2], dtype=float)
        self.trajectoire.append(pos_xy)
        cv2.circle(self.zone_parcourue, self._monde_vers_px(*pos_xy), 16, 90, -1)

    def dessiner(self, yaw, titre, sous_titre):
        img = np.zeros((self.taille_px, self.taille_px, 3), dtype=np.uint8)
        img[:, :] = (25, 18, 12)
        img[self.zone_parcourue > 0] = (65, 55, 30)

        # Quadrillage tous les 10 m
        pas_px = int(10.0 * self.echelle_px_m)
        for k in range(0, self.taille_px, max(1, pas_px)):
            cv2.line(img, (k, 0), (k, self.taille_px), (40, 35, 30), 1)
            cv2.line(img, (0, k), (self.taille_px, k), (40, 35, 30), 1)

        if len(self.trajectoire) >= 2:
            pts = np.array([self._monde_vers_px(p[0], p[1]) for p in self.trajectoire], dtype=np.int32)
            cv2.polylines(img, [pts], False, self.couleur, 2)

        if self.trajectoire:
            p_cur = self._monde_vers_px(*self.trajectoire[-1])
            cv2.circle(img, p_cur, 5, self.couleur, -1)
            fleche = (
                int(p_cur[0] + 18 * np.cos(yaw)),
                int(p_cur[1] - 18 * np.sin(yaw)),
            )
            cv2.arrowedLine(img, p_cur, fleche, self.couleur, 2, tipLength=0.35)

        cv2.putText(img, titre, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 235, 235), 1)
        cv2.putText(img, sous_titre, (10, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.44, self.couleur, 1)
        return img
