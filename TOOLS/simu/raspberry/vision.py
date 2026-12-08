from dataclasses import dataclass, replace
from pathlib import Path
import time
import cv2
import numpy as np
import config as P

try:
    from ultralytics import YOLO
    ULTRALYTICS_DISPO = True
except ImportError:
    ULTRALYTICS_DISPO = False

RACINE_SIMU = Path(__file__).resolve().parent.parent


@dataclass
class Boite:
    """Boite de detection, en pixels de l'image complete."""
    x: float
    y: float
    largeur: float
    hauteur: float
    cx: float
    cy: float
    aire: float
    conf: float
    espece: str

    @classmethod
    def depuis_coins(cls, x1, y1, x2, y2, conf, espece):
        bw, bh = float(x2 - x1), float(y2 - y1)
        return cls(float(x1), float(y1), bw, bh, x1 + bw * 0.5, y1 + bh * 0.5,
                   max(1.0, bw * bh), conf, espece)

    def rect(self):
        return (self.x, self.y, self.largeur, self.hauteur)


class Observation:
    """Resultat de l'analyse d'une image : erreurs normalisees dans [-1, 1] (0 = centre de l'image)."""

    def __init__(self, trouvee, err_x, err_y, ratio_aire, frame_annotee, taux_aire, vx_norm, vy_norm):
        self.trouvee = trouvee
        self.err_x = err_x
        self.err_y = err_y
        self.ratio_aire = ratio_aire        # aire de la cible / aire de l'image
        self.frame_annotee = frame_annotee
        self.taux_aire = taux_aire          # variation relative d'aire (1/s) : >0 la cible grossit
        self.vx_norm = vx_norm              # vitesse apparente de la cible dans l'image (1/s)
        self.vy_norm = vy_norm


class DetecteurCibleVision:
    """Detection de cible (YOLOv8 OBSEA + suivi optique + recherche ROI par mouvement)."""

    def __init__(self, chemin_poids=P.CHEMIN_POIDS_YOLO):
        self.hsv_min = np.array(P.HSV_CIBLE_MIN, dtype=np.uint8)
        self.hsv_max = np.array(P.HSV_CIBLE_MAX, dtype=np.uint8)

        self.conf_seuil = P.VISION_CONF_SEUIL
        self.taille_entree = P.VISION_TAILLE_ENTREE
        self.intervalle_yolo = max(1, int(P.VISION_INTERVALLE_YOLO))

        self.modele = None
        self.cible_precedente = None
        self.etat_prec = None
        self.derniere_boite = None          # Boite de la cible suivie
        self.toutes_boites = []             # rectangles (x, y, l, h) elargis de toutes les detections
        self.compteur_frames = 0
        self.dt_depuis_obs = 0.0
        self.passes_manquees = 0
        self.vx_norm = 0.0
        self.vy_norm = 0.0
        self.taux_aire = 0.0

        # Etat du suivi optique inter-frames et recherche ROI par mouvement
        self.gris_prec = None
        self.points_suivi = None
        self.points_fond_prec = None

        p_weights = RACINE_SIMU / chemin_poids
        if not ULTRALYTICS_DISPO:
            print("[VISION] ultralytics absent -> repli HSV.")
        elif p_weights.exists():
            self.modele = YOLO(str(p_weights))
            print(f"[VISION] YOLOv8 charge : {p_weights.name} (1 frame / {self.intervalle_yolo} + suivi optique)")
        else:
            print(f"[VISION] Poids introuvables ({p_weights}) -> repli HSV.")

    def reset(self):
        self._reset_suivi()
        self.gris_prec = None
        self.compteur_frames = 0

    def _reset_suivi(self):
        self.cible_precedente = None
        self.etat_prec = None
        self.derniere_boite = None
        self.toutes_boites = []
        self.points_suivi = None
        self.points_fond_prec = None
        self.dt_depuis_obs = 0.0
        self.passes_manquees = 0
        self.vx_norm = 0.0
        self.vy_norm = 0.0
        self.taux_aire = 0.0

    def boites_a_exclure(self):
        """Rectangles (x, y, l, h) que le SLAM doit ignorer : toutes les detections + la cible suivie."""
        rects = list(self.toutes_boites)
        if self.derniere_boite is not None:
            rects.append(self.derniere_boite.rect())
        return rects

    # ------------------------------------------------------------------ point d'entree

    def analyser(self, frame_bgr, dt=0.04):
        if self.modele is None:
            res = self._analyser_hsv(frame_bgr)
        else:
            self.dt_depuis_obs += max(1e-3, float(dt))
            gris = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
            rois_mvt = self._detecter_rois_mouvement(gris)

            lancer_yolo = (self.compteur_frames % self.intervalle_yolo == 0)
            self.compteur_frames += 1

            if lancer_yolo:
                res = self._analyser_yolo(frame_bgr, gris, rois_mvt)
            else:
                res = self._suivre_entre_yolo(frame_bgr, gris)

            self.gris_prec = gris

        trouvee, err_x, err_y, ratio_aire, frame_out = res
        return Observation(trouvee, err_x, err_y, ratio_aire, frame_out,
                           self.taux_aire, self.vx_norm, self.vy_norm)

    # ------------------------------------------------------------------ utilitaires

    @staticmethod
    def _elargir_boite(rect, w, h):
        """Agrandit un rectangle (x, y, l, h) pour couvrir le deplacement entre deux passes YOLO."""
        x, y, bw, bh = rect
        nbw = bw * P.VISION_ELARGISSEMENT_BOITE
        nbh = bh * P.VISION_ELARGISSEMENT_BOITE
        nx = max(0.0, x - 0.5 * (nbw - bw))
        ny = max(0.0, y - 0.5 * (nbh - bh))
        nbw = min(float(w) - nx, nbw)
        nbh = min(float(h) - ny, nbh)
        return (nx, ny, nbw, nbh)

    @staticmethod
    def _erreurs_norm(cx, cy, w, h):
        err_x = (cx - w * 0.5) / (w * 0.5)
        err_y = (cy - h * 0.5) / (h * 0.5)
        return float(err_x), float(err_y)

    def _annoter_cible(self, frame, x, y, bw, bh, cx, cy, texte, couleur=(0, 255, 0)):
        h, w = frame.shape[:2]
        ix, iy, ibw, ibh = int(x), int(y), int(bw), int(bh)
        icx, icy = int(cx), int(cy)
        cv2.rectangle(frame, (ix, iy), (ix + ibw, iy + ibh), couleur, 2)
        cv2.circle(frame, (icx, icy), 4, (0, 0, 255), -1)
        cv2.line(frame, (w // 2, h // 2), (icx, icy), (255, 255, 0), 1)
        cv2.putText(frame, texte, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.50, couleur, 2)

    @staticmethod
    def _dessiner_boite(frame, b, texte, couleur):
        cv2.rectangle(frame, (int(b.x), int(b.y)), (int(b.x + b.largeur), int(b.y + b.hauteur)), couleur, 1)
        cv2.putText(frame, texte, (int(b.x), max(15, int(b.y) - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, couleur, 1)

    def _maj_cinematique(self, cx, cy, aire, w, h):
        """Met a jour vx_norm, vy_norm et taux_aire en base de temps simulee (filtre passe-bas)."""
        if self.etat_prec is not None and self.dt_depuis_obs > 1e-3:
            cx_p, cy_p, aire_p = self.etat_prec
            dt_obs = self.dt_depuis_obs
            vx_inst = ((cx - cx_p) / (w * 0.5)) / dt_obs
            vy_inst = ((cy - cy_p) / (h * 0.5)) / dt_obs
            taux_inst = ((aire - aire_p) / max(aire_p, 1.0)) / dt_obs
            a = P.VISION_LISSAGE_CINEMATIQUE
            self.vx_norm = (1.0 - a) * self.vx_norm + a * vx_inst
            self.vy_norm = (1.0 - a) * self.vy_norm + a * vy_inst
            self.taux_aire = (1.0 - a) * self.taux_aire + a * taux_inst
        self.etat_prec = (cx, cy, aire)
        self.dt_depuis_obs = 0.0

    def _init_points_optiques(self, gris, b):
        """Selectionne des points d'interet au coeur du poisson (marge 20%)."""
        h, w = gris.shape
        mx, my = b.largeur * 0.20, b.hauteur * 0.20
        x1, y1 = max(0, int(b.x + mx)), max(0, int(b.y + my))
        x2, y2 = min(w, int(b.x + b.largeur - mx)), min(h, int(b.y + b.hauteur - my))
        if x2 - x1 < 8 or y2 - y1 < 8:
            self.points_suivi = None
            return

        masque = np.zeros_like(gris)
        masque[y1:y2, x1:x2] = 255
        self.points_suivi = cv2.goodFeaturesToTrack(
            gris, maxCorners=20, qualityLevel=0.05, minDistance=4, mask=masque
        )

    # ------------------------------------------------------------------ YOLO

    def _detecter(self, image, conf_min, decalage=(0, 0)):
        """Lance YOLO sur une image (ou un crop) ; boites en coordonnees de l'image complete."""
        res = self.modele.predict(image, conf=conf_min, imgsz=self.taille_entree, verbose=False)[0]
        if res.boxes is None:
            return []
        dx, dy = decalage
        boites = []
        for box in res.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            espece = self.modele.names.get(int(box.cls[0]), "fish")
            boites.append(Boite.depuis_coins(x1 + dx, y1 + dy, x2 + dx, y2 + dy, float(box.conf[0]), espece))
        return boites

    @staticmethod
    def _coherente_avec(b, aire_prec):
        """Une boite dont l'aire change trop d'une passe a l'autre n'est pas la cible suivie."""
        mini, maxi = P.VISION_COHERENCE_AIRE
        return mini * aire_prec <= b.aire <= maxi * aire_prec

    # ------------------------------------------------------------------ recherche par mouvement

    def _detecter_rois_mouvement(self, gris):
        """Isole les zones ou un objet bouge differemment du decor marin.

        Le mouvement propre de la camera est estime (similitude + RANSAC) sur des points du fond ;
        les points dont le residu depasse un seuil sont des objets mobiles, regroupes en ROI.
        """
        h, w = gris.shape[:2]
        rois = []
        taille_crop = P.VISION_ROI_TAILLE_PX

        if self.gris_prec is not None and self.points_fond_prec is not None and len(self.points_fond_prec) >= 12:
            pts_cur, statut, _ = cv2.calcOpticalFlowPyrLK(
                self.gris_prec, gris, self.points_fond_prec, None, winSize=(21, 21), maxLevel=3
            )
            ok = (statut.flatten() == 1)
            if np.sum(ok) >= 12:
                p0 = self.points_fond_prec[ok].reshape(-1, 2)
                p1 = pts_cur[ok].reshape(-1, 2)

                M, inliers = cv2.estimateAffinePartial2D(
                    p0, p1, method=cv2.RANSAC, ransacReprojThreshold=2.5
                )
                if M is not None and inliers is not None:
                    p0_h = np.hstack([p0, np.ones((len(p0), 1), dtype=np.float32)])
                    p1_pred = p0_h @ M.T
                    residus = np.linalg.norm(p1 - p1_pred, axis=1)

                    mobiles = p1[residus > P.VISION_ROI_RESIDU_PX]
                    utilises = np.zeros(len(mobiles), dtype=bool)
                    for i in range(len(mobiles)):
                        if utilises[i] or len(rois) >= P.VISION_ROI_MAX:
                            continue
                        dists = np.linalg.norm(mobiles - mobiles[i], axis=1)
                        proches = dists < P.VISION_ROI_RAYON_GROUPE_PX
                        groupe = mobiles[proches]
                        utilises[proches] = True

                        if len(groupe) >= 3:
                            cx, cy = np.mean(groupe, axis=0)
                            demi = taille_crop // 2
                            x1 = int(np.clip(cx - demi, 0, max(0, w - taille_crop)))
                            y1 = int(np.clip(cy - demi, 0, max(0, h - taille_crop)))
                            x2 = min(w, x1 + taille_crop)
                            y2 = min(h, y1 + taille_crop)
                            rois.append((x1, y1, x2, y2))

        self.points_fond_prec = cv2.goodFeaturesToTrack(
            gris, maxCorners=110, qualityLevel=0.01, minDistance=18
        )
        return rois

    def _rechercher_dans_rois_mouvement(self, frame_bgr, frame_out, rois):
        """Relance YOLOv8 en zoomant sur les zones mobiles detectees avant acquisition."""
        h, w = frame_bgr.shape[:2]
        aire_image = float(max(1, w * h))
        conf_min = max(P.VISION_CONF_MIN_ROI, self.conf_seuil * P.VISION_FACTEUR_CONF_RECHERCHE)
        candidates = []

        for (ax1, ay1, ax2, ay2) in rois:
            cv2.rectangle(frame_out, (ax1, ay1), (ax2, ay2), (255, 140, 0), 1)
            crop = frame_bgr[ay1:ay2, ax1:ax2]
            if crop.size == 0:
                continue

            for b in self._detecter(crop, conf_min, decalage=(ax1, ay1)):
                if not (P.VISION_RATIO_AIRE_MIN_ROI <= b.aire / aire_image <= P.VISION_RATIO_AIRE_MAX):
                    continue
                self.toutes_boites.append(self._elargir_boite(b.rect(), w, h))
                self._dessiner_boite(frame_out, b, f"{b.espece} ROI {b.conf:.2f}", (0, 165, 255))
                candidates.append(b)

        return max(candidates, key=lambda b: b.aire * b.conf, default=None)

    def _relancer_yolo_aire(self, frame_bgr):
        """Relance YOLOv8 en zoomant sur l'aire autour de la derniere boite suivie."""
        prec = self.derniere_boite
        if prec is None:
            return None

        h, w = frame_bgr.shape[:2]
        marge = max(prec.largeur, prec.hauteur) * P.VISION_MARGE_RELANCE
        ax1 = max(0, int(prec.cx - marge))
        ay1 = max(0, int(prec.cy - marge))
        ax2 = min(w, int(prec.cx + marge))
        ay2 = min(h, int(prec.cy + marge))
        if ax2 - ax1 < 32 or ay2 - ay1 < 32:
            return None

        conf_min = max(P.VISION_CONF_MIN_RELANCE, self.conf_seuil * P.VISION_FACTEUR_CONF_RECHERCHE)
        candidates = []
        for b in self._detecter(frame_bgr[ay1:ay2, ax1:ax2], conf_min, decalage=(ax1, ay1)):
            self.toutes_boites.append(self._elargir_boite(b.rect(), w, h))
            if self._coherente_avec(b, prec.aire):
                candidates.append(b)
        return max(candidates, key=lambda b: b.aire * b.conf, default=None)

    # ------------------------------------------------------------------ detection YOLO (1 image sur N)

    def _analyser_yolo(self, frame_bgr, gris, rois_mvt):
        frame_out = frame_bgr.copy()
        h, w = frame_bgr.shape[:2]
        self.toutes_boites = []

        t0 = time.perf_counter()
        boites = self._detecter(frame_bgr, self.conf_seuil)
        dt_ms = (time.perf_counter() - t0) * 1000.0

        meilleure = self._choisir_cible(boites, w, h, frame_out)

        if meilleure is None and self.derniere_boite is not None:
            meilleure = self._relancer_yolo_aire(frame_bgr)

        if meilleure is None and self.derniere_boite is None and rois_mvt:
            meilleure = self._rechercher_dans_rois_mouvement(frame_bgr, frame_out, rois_mvt)

        if meilleure is None:
            return self._cible_manquee(frame_bgr, gris, frame_out, dt_ms)
        return self._accepter_cible(meilleure, gris, frame_out, dt_ms, w, h)

    def _choisir_cible(self, boites, w, h, frame_out):
        """Filtre les detections, memorise toutes les valides (pour le SLAM) et renvoie la meilleure."""
        aire_image = float(max(1, w * h))
        candidates = []

        for b in boites:
            ratio = b.aire / aire_image
            touche_4_bords = (b.x <= 2 and b.y <= 2 and b.x + b.largeur >= w - 2 and b.y + b.hauteur >= h - 2)
            if ratio < P.VISION_RATIO_AIRE_MIN or touche_4_bords:
                continue

            # Toutes les detections valides sont exclues du SLAM, meme si ce n'est pas la cible
            self.toutes_boites.append(self._elargir_boite(b.rect(), w, h))

            if self.derniere_boite is None:
                if ratio > P.VISION_RATIO_AIRE_MAX:
                    continue
            elif not self._coherente_avec(b, self.derniere_boite.aire):
                continue

            self._dessiner_boite(frame_out, b, f"{b.espece} {b.conf:.2f}", (255, 180, 0))
            candidates.append(b)

        return max(candidates, key=self._score_continuite, default=None)

    def _score_continuite(self, b):
        """Aire x confiance, favorisant la boite proche de la cible precedente (continuite du suivi)."""
        bonus = 1.0
        if self.cible_precedente is not None:
            dist = np.hypot(b.cx - self.cible_precedente[0], b.cy - self.cible_precedente[1])
            bonus = 1.0 + P.VISION_BONUS_CONTINUITE * np.exp(-dist / P.VISION_PORTEE_CONTINUITE_PX)
        return b.aire * b.conf * bonus

    def _cible_manquee(self, frame_bgr, gris, frame_out, dt_ms):
        """Aucune cible a cette passe : on tolere quelques passes sur le suivi optique, puis on la declare perdue."""
        self.passes_manquees += 1
        suivi_ok = (self.points_suivi is not None and len(self.points_suivi) >= 5)
        max_graces = P.VISION_PASSES_GRACE_SUIVI if suivi_ok else P.VISION_PASSES_GRACE_SANS_SUIVI
        if self.passes_manquees <= max_graces and self.derniere_boite is not None:
            return self._suivre_entre_yolo(frame_bgr, gris)

        self._reset_suivi()
        cv2.putText(frame_out, f"CIBLE : PERDUE ({dt_ms:.0f} ms)", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 165, 255), 2)
        return False, 0.0, 0.0, 0.0, frame_out

    def _accepter_cible(self, b, gris, frame_out, dt_ms, w, h):
        self.passes_manquees = 0
        self.cible_precedente = (b.cx, b.cy)
        self.derniere_boite = b
        self._init_points_optiques(gris, b)
        self._maj_cinematique(b.cx, b.cy, b.aire, w, h)

        err_x, err_y = self._erreurs_norm(b.cx, b.cy, w, h)
        label = (f"{b.espece} ({b.conf:.2f}) | {dt_ms:.0f}ms | dA={self.taux_aire:+.2f}/s"
                 f" | err=({err_x:+.2f}, {err_y:+.2f})")
        self._annoter_cible(frame_out, b.x, b.y, b.largeur, b.hauteur, b.cx, b.cy, label, (0, 255, 0))
        return True, err_x, err_y, b.aire / float(max(1, w * h)), frame_out

    # ------------------------------------------------------------------ suivi optique entre deux passes YOLO

    def _suivre_entre_yolo(self, frame_bgr, gris):
        """Fait glisser la boite (mediane du flux) et estime la variation d'aire (dilatation du nuage de points)."""
        frame_out = frame_bgr.copy()
        h, w = frame_bgr.shape[:2]
        aire_image = float(max(1, w * h))

        b = self.derniere_boite
        if b is None:
            cv2.putText(frame_out, "CIBLE : PERDUE (Suivi)", (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 165, 255), 2)
            return False, 0.0, 0.0, 0.0, frame_out

        if self.gris_prec is not None and self.points_suivi is not None and len(self.points_suivi) >= 3:
            pts_nouv, statut, _ = cv2.calcOpticalFlowPyrLK(self.gris_prec, gris, self.points_suivi, None)
            bons_nouv = pts_nouv[statut == 1]
            bons_anc = self.points_suivi[statut == 1]

            if len(bons_nouv) >= 3:
                dx, dy = np.median(bons_nouv - bons_anc, axis=0)
                cx = float(np.clip(b.cx + dx, 0.0, w))
                cy = float(np.clip(b.cy + dy, 0.0, h))
                bw, bh = b.largeur, b.hauteur

                # Echelle : rapport des distances au barycentre du nuage, avant / apres
                c_anc = np.mean(bons_anc, axis=0)
                c_nouv = np.mean(bons_nouv, axis=0)
                r_anc = np.linalg.norm(bons_anc - c_anc, axis=1)
                r_nouv = np.linalg.norm(bons_nouv - c_nouv, axis=1)
                valides = r_anc > 2.0
                if np.any(valides):
                    e_min, e_max = P.VISION_ECHELLE_SUIVI_LIMITES
                    echelle = float(np.clip(np.median(r_nouv[valides] / r_anc[valides]), e_min, e_max))
                    bw = min(w * P.VISION_BOITE_MAX_IMAGE, bw * echelle)
                    bh = min(h * P.VISION_BOITE_MAX_IMAGE, bh * echelle)

                b = replace(b, x=cx - bw * 0.5, y=cy - bh * 0.5, largeur=bw, hauteur=bh,
                            cx=cx, cy=cy, aire=max(1.0, bw * bh))
                self.derniere_boite = b
                self.cible_precedente = (cx, cy)
                self.points_suivi = bons_nouv.reshape(-1, 1, 2)
                self._maj_cinematique(cx, cy, b.aire, w, h)

                for pt in bons_nouv:
                    cv2.circle(frame_out, (int(pt[0]), int(pt[1])), 2, (0, 255, 255), -1)

        err_x, err_y = self._erreurs_norm(b.cx, b.cy, w, h)
        label = (f"{b.espece} ({b.conf:.2f}) [SUIVI] | dA={self.taux_aire:+.2f}/s"
                 f" | err=({err_x:+.2f}, {err_y:+.2f})")
        self._annoter_cible(frame_out, b.x, b.y, b.largeur, b.hauteur, b.cx, b.cy, label, (0, 220, 180))
        return True, err_x, err_y, b.aire / aire_image, frame_out

    # ------------------------------------------------------------------ repli sans YOLO

    def _analyser_hsv(self, frame_bgr):
        frame_out = frame_bgr.copy()
        h, w = frame_bgr.shape[:2]
        aire_image = float(max(1, w * h))

        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        masque = cv2.inRange(hsv, self.hsv_min, self.hsv_max)
        masque = cv2.morphologyEx(masque, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))

        contours, _ = cv2.findContours(masque, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            self._reset_suivi()
            cv2.putText(frame_out, "CIBLE : PERDUE (HSV)", (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 165, 255), 2)
            return False, 0.0, 0.0, 0.0, frame_out

        c_max = max(contours, key=cv2.contourArea)
        aire = float(cv2.contourArea(c_max))
        if aire < P.VISION_AIRE_MIN_HSV_PX:
            self._reset_suivi()
            return False, 0.0, 0.0, 0.0, frame_out

        x, y, bw, bh = cv2.boundingRect(c_max)
        cx, cy = x + bw // 2, y + bh // 2
        self.toutes_boites = [self._elargir_boite((x, y, bw, bh), w, h)]
        err_x, err_y = self._erreurs_norm(cx, cy, w, h)

        label = f"CIBLE HSV | err=({err_x:+.2f}, {err_y:+.2f}) | aire={int(aire)}"
        self._annoter_cible(frame_out, x, y, bw, bh, cx, cy, label, (0, 255, 0))
        return True, err_x, err_y, aire / aire_image, frame_out
