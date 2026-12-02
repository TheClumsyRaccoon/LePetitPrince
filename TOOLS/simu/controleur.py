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


class Pid:
    """Regulateur PID avec anti-saturation (anti-windup)."""

    def __init__(self, kp, ki, kd, sortie_min, sortie_max):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.sortie_min = sortie_min
        self.sortie_max = sortie_max
        self.integrale = 0.0
        self.erreur_prec = 0.0

    def reset(self):
        self.integrale = 0.0
        self.erreur_prec = 0.0

    def calculer(self, consigne, mesure, dt, erreur_forcee=None):
        if dt <= 0.0:
            return 0.0

        erreur = (consigne - mesure) if erreur_forcee is None else erreur_forcee
        self.integrale += erreur * dt

        terme_i = self.ki * self.integrale
        if self.ki > 1e-6:
            if terme_i > self.sortie_max:
                terme_i = self.sortie_max
                self.integrale = self.sortie_max / self.ki
            elif terme_i < self.sortie_min:
                terme_i = self.sortie_min
                self.integrale = self.sortie_min / self.ki

        terme_d = (erreur - self.erreur_prec) / dt
        self.erreur_prec = erreur

        sortie = (self.kp * erreur) + terme_i + (self.kd * terme_d)
        return float(np.clip(sortie, self.sortie_min, self.sortie_max))


class DetecteurCibleVision:
    """Detection de cible (YOLOv8 OBSEA + suivi optique + recherche ROI par mouvement)."""

    def __init__(self, chemin_poids="weights/yolov8x_21sp_5364img.pt"):
        self.hsv_min = np.array([5, 130, 100], dtype=np.uint8)
        self.hsv_max = np.array([22, 255, 255], dtype=np.uint8)

        self.conf_seuil = P.VISION_CONF_SEUIL
        self.taille_entree = P.VISION_TAILLE_ENTREE
        self.intervalle_yolo = max(1, int(P.VISION_INTERVALLE_YOLO))

        self.modele = None
        self.cible_precedente = None
        self.etat_prec = None
        self.derniere_boite = None
        self.toutes_boites = []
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

        p_weights = Path(__file__).resolve().parent / chemin_poids
        if not ULTRALYTICS_DISPO:
            print("[VISION] ultralytics absent -> repli HSV.")
        elif p_weights.exists():
            self.modele = YOLO(str(p_weights))
            print(f"[VISION] YOLOv8 charge : {p_weights.name} (1 frame / {self.intervalle_yolo} + suivi optique)")
        else:
            print(f"[VISION] Poids introuvables ({p_weights}) -> repli HSV.")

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

    @staticmethod
    def _elargir_boite(x, y, bw, bh, w, h, facteur=1.15):
        """Agrandit une boite de +15% pour couvrir le deplacement entre deux passes YOLO."""
        nbw = bw * facteur
        nbh = bh * facteur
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

    def _init_points_optiques(self, gris, x, y, bw, bh):
        """Selectionne des points d'interet au coeur du poisson (marge 20%)."""
        h, w = gris.shape
        mx, my = bw * 0.20, bh * 0.20
        x1, y1 = max(0, int(x + mx)), max(0, int(y + my))
        x2, y2 = min(w, int(x + bw - mx)), min(h, int(y + bh - my))
        if x2 - x1 < 8 or y2 - y1 < 8:
            self.points_suivi = None
            return

        masque = np.zeros_like(gris)
        masque[y1:y2, x1:x2] = 255
        self.points_suivi = cv2.goodFeaturesToTrack(
            gris, maxCorners=20, qualityLevel=0.05, minDistance=4, mask=masque
        )

    def _maj_cinematique(self, cx, cy, aire, w, h):
        """Met a jour vx_norm, vy_norm et taux_aire en base de temps simulee."""
        if self.etat_prec is not None and self.dt_depuis_obs > 1e-3:
            cx_p, cy_p, aire_p = self.etat_prec
            dt_obs = self.dt_depuis_obs
            vx_inst = ((cx - cx_p) / (w * 0.5)) / dt_obs
            vy_inst = ((cy - cy_p) / (h * 0.5)) / dt_obs
            taux_inst = ((aire - aire_p) / max(aire_p, 1.0)) / dt_obs
            self.vx_norm = 0.6 * self.vx_norm + 0.4 * vx_inst
            self.vy_norm = 0.6 * self.vy_norm + 0.4 * vy_inst
            self.taux_aire = 0.6 * self.taux_aire + 0.4 * taux_inst
        self.etat_prec = (cx, cy, aire)
        self.dt_depuis_obs = 0.0

    def _detecter_rois_mouvement(self, gris, max_rois=2, taille_crop=224):
        """Isole les zones ou un objet bouge differemment du decor marin."""
        h, w = gris.shape[:2]
        rois = []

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

                    mobiles = p1[residus > 3.5]
                    utilises = np.zeros(len(mobiles), dtype=bool)
                    for i in range(len(mobiles)):
                        if utilises[i] or len(rois) >= max_rois:
                            continue
                        dists = np.linalg.norm(mobiles - mobiles[i], axis=1)
                        groupe = mobiles[dists < 75.0]
                        utilises[dists < 75.0] = True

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
        meilleure = None
        meilleur_score = -1.0

        for (ax1, ay1, ax2, ay2) in rois:
            cv2.rectangle(frame_out, (ax1, ay1), (ax2, ay2), (255, 140, 0), 1)
            crop = frame_bgr[ay1:ay2, ax1:ax2]
            if crop.size == 0:
                continue

            res = self.modele.predict(
                crop,
                conf=max(0.18, self.conf_seuil * 0.65),
                imgsz=self.taille_entree,
                verbose=False,
            )[0]
            if res.boxes is None:
                continue

            for box in res.boxes:
                bx1, by1, bx2, by2 = map(int, box.xyxy[0].tolist())
                x1, y1, x2, y2 = bx1 + ax1, by1 + ay1, bx2 + ax1, by2 + ay1
                bw, bh = float(x2 - x1), float(y2 - y1)
                aire = max(1.0, bw * bh)
                if (aire / aire_image) < 0.0005 or (aire / aire_image) > 0.55:
                    continue

                conf = float(box.conf[0])
                espece = self.modele.names.get(int(box.cls[0]), "fish")
                cx, cy = x1 + bw * 0.5, y1 + bh * 0.5
                self.toutes_boites.append(self._elargir_boite(x1, y1, bw, bh, w, h))

                cv2.rectangle(frame_out, (x1, y1), (x2, y2), (0, 165, 255), 1)
                cv2.putText(frame_out, f"{espece} ROI {conf:.2f}", (x1, max(15, y1 - 4)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 165, 255), 1)

                score = aire * conf
                if score > meilleur_score:
                    meilleur_score = score
                    meilleure = [float(x1), float(y1), bw, bh, cx, cy, aire, conf, espece]

        return meilleure

    def analyser(self, frame_bgr, dt=0.04):
        """Retourne (trouvee, err_x_norm, err_y_norm, ratio_aire, frame_annotee)."""
        if self.modele is None:
            return self._analyser_hsv(frame_bgr)

        self.dt_depuis_obs += max(1e-3, float(dt))
        gris = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        rois_mvt = self._detecter_rois_mouvement(gris, max_rois=2, taille_crop=224)

        lancer_yolo = (self.compteur_frames % self.intervalle_yolo == 0)
        self.compteur_frames += 1

        if lancer_yolo:
            res = self._analyser_yolo(frame_bgr, gris, rois_mvt)
        else:
            res = self._suivre_entre_yolo(frame_bgr, gris)

        self.gris_prec = gris
        return res

    def _relancer_yolo_aire(self, frame_bgr):
        """Relance YOLOv8 en zoomant sur l'aire autour de la derniere boite suivie."""
        if self.derniere_boite is None:
            return None

        h, w = frame_bgr.shape[:2]
        _, _, bw, bh, cx, cy, aire_prec, _, _ = self.derniere_boite
        marge = max(bw, bh) * 1.5
        ax1 = max(0, int(cx - marge))
        ay1 = max(0, int(cy - marge))
        ax2 = min(w, int(cx + marge))
        ay2 = min(h, int(cy + marge))
        if ax2 - ax1 < 32 or ay2 - ay1 < 32:
            return None

        aire_crop = frame_bgr[ay1:ay2, ax1:ax2]
        res = self.modele.predict(
            aire_crop,
            conf=max(0.15, self.conf_seuil * 0.65),
            imgsz=self.taille_entree,
            verbose=False,
        )[0]
        if res.boxes is None:
            return None

        meilleure = None
        meilleur_score = -1.0
        for box in res.boxes:
            bx1, by1, bx2, by2 = map(int, box.xyxy[0].tolist())
            x1, y1, x2, y2 = bx1 + ax1, by1 + ay1, bx2 + ax1, by2 + ay1
            nbw, nbh = float(x2 - x1), float(y2 - y1)
            naire = max(1.0, nbw * nbh)
            self.toutes_boites.append(self._elargir_boite(x1, y1, nbw, nbh, w, h))

            if naire > 2.5 * aire_prec or naire < 0.3 * aire_prec:
                continue

            conf = float(box.conf[0])
            espece = self.modele.names.get(int(box.cls[0]), "fish")
            ncx, ncy = x1 + nbw * 0.5, y1 + nbh * 0.5
            score = naire * conf
            if score > meilleur_score:
                meilleur_score = score
                meilleure = [float(x1), float(y1), nbw, nbh, ncx, ncy, naire, conf, espece]
        return meilleure

    def _analyser_yolo(self, frame_bgr, gris, rois_mvt):
        frame_out = frame_bgr.copy()
        h, w = frame_bgr.shape[:2]
        aire_image = float(max(1, w * h))
        self.toutes_boites = []

        t0 = time.perf_counter()
        res = self.modele.predict(
            frame_bgr,
            conf=self.conf_seuil,
            imgsz=self.taille_entree,
            verbose=False,
        )[0]
        dt_ms = (time.perf_counter() - t0) * 1000.0

        meilleure = None
        meilleur_score = -1.0

        if res.boxes is not None:
            for box in res.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                conf = float(box.conf[0])
                espece = self.modele.names.get(int(box.cls[0]), "fish")

                bw, bh = float(x2 - x1), float(y2 - y1)
                cx, cy = x1 + bw * 0.5, y1 + bh * 0.5
                aire = max(1.0, bw * bh)
                ratio_boite = aire / aire_image

                touche_4_bords = (x1 <= 2 and y1 <= 2 and x2 >= w - 2 and y2 >= h - 2)
                if ratio_boite < 0.001 or touche_4_bords:
                    continue

                # Enregistre toutes les detections valides (+15%) pour l'exclusion SLAM
                # avant le filtre de coherence d'aire de la cible suivie
                self.toutes_boites.append(self._elargir_boite(x1, y1, bw, bh, w, h))

                if self.derniere_boite is None:
                    if ratio_boite > 0.55:
                        continue
                else:
                    aire_prec = self.derniere_boite[6]
                    if aire > 2.5 * aire_prec or aire < 0.3 * aire_prec:
                        continue

                cv2.rectangle(frame_out, (x1, y1), (x2, y2), (255, 180, 0), 1)
                cv2.putText(frame_out, f"{espece} {conf:.2f}", (x1, max(15, y1 - 4)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 180, 0), 1)

                bonus = 1.0
                if self.cible_precedente is not None:
                    dist = np.hypot(cx - self.cible_precedente[0], cy - self.cible_precedente[1])
                    bonus = 1.0 + 1.5 * np.exp(-dist / 120.0)

                score = aire * conf * bonus
                if score > meilleur_score:
                    meilleur_score = score
                    meilleure = [float(x1), float(y1), bw, bh, cx, cy, aire, conf, espece]

        if meilleure is None and self.derniere_boite is not None:
            meilleure = self._relancer_yolo_aire(frame_bgr)

        if meilleure is None and self.derniere_boite is None and rois_mvt:
            meilleure = self._rechercher_dans_rois_mouvement(frame_bgr, frame_out, rois_mvt)

        if meilleure is None:
            self.passes_manquees += 1
            pts_ok = (self.points_suivi is not None and len(self.points_suivi) >= 5)
            max_graces = 8 if pts_ok else 2
            if self.passes_manquees <= max_graces and self.derniere_boite is not None:
                return self._suivre_entre_yolo(frame_bgr, gris)
            self._reset_suivi()
            cv2.putText(frame_out, f"CIBLE : PERDUE ({dt_ms:.0f} ms)", (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 165, 255), 2)
            return False, 0.0, 0.0, 0.0, frame_out

        self.passes_manquees = 0
        x, y, bw, bh, cx, cy, aire, conf, espece = meilleure
        self.cible_precedente = (cx, cy)
        self.derniere_boite = meilleure
        self._init_points_optiques(gris, x, y, bw, bh)
        self._maj_cinematique(cx, cy, aire, w, h)

        err_x, err_y = self._erreurs_norm(cx, cy, w, h)
        label = f"{espece} ({conf:.2f}) | {dt_ms:.0f}ms | dA={self.taux_aire:+.2f}/s | err=({err_x:+.2f}, {err_y:+.2f})"
        self._annoter_cible(frame_out, x, y, bw, bh, cx, cy, label, (0, 255, 0))
        return True, err_x, err_y, aire / aire_image, frame_out

    def _suivre_entre_yolo(self, frame_bgr, gris):
        """Fait glisser la boite et estime la variation d'aire via flux optique."""
        frame_out = frame_bgr.copy()
        h, w = frame_bgr.shape[:2]
        aire_image = float(max(1, w * h))

        if self.derniere_boite is None:
            cv2.putText(frame_out, "CIBLE : PERDUE (Suivi)", (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 165, 255), 2)
            return False, 0.0, 0.0, 0.0, frame_out

        x, y, bw, bh, cx, cy, aire, conf, espece = self.derniere_boite

        if self.gris_prec is not None and self.points_suivi is not None and len(self.points_suivi) >= 3:
            pts_nouv, statut, _ = cv2.calcOpticalFlowPyrLK(self.gris_prec, gris, self.points_suivi, None)
            bons_nouv = pts_nouv[statut == 1]
            bons_anc = self.points_suivi[statut == 1]

            if len(bons_nouv) >= 3:
                dx, dy = np.median(bons_nouv - bons_anc, axis=0)
                cx = float(np.clip(cx + dx, 0.0, w))
                cy = float(np.clip(cy + dy, 0.0, h))

                c_anc = np.mean(bons_anc, axis=0)
                c_nouv = np.mean(bons_nouv, axis=0)
                r_anc = np.linalg.norm(bons_anc - c_anc, axis=1)
                r_nouv = np.linalg.norm(bons_nouv - c_nouv, axis=1)
                valides = r_anc > 2.0
                if np.any(valides):
                    echelle = float(np.clip(np.median(r_nouv[valides] / r_anc[valides]), 0.85, 1.15))
                    bw = min(w * 0.90, bw * echelle)
                    bh = min(h * 0.90, bh * echelle)

                x = cx - bw * 0.5
                y = cy - bh * 0.5
                aire = max(1.0, bw * bh)

                self.derniere_boite = [x, y, bw, bh, cx, cy, aire, conf, espece]
                self.cible_precedente = (cx, cy)
                self.points_suivi = bons_nouv.reshape(-1, 1, 2)
                self._maj_cinematique(cx, cy, aire, w, h)

                for pt in bons_nouv:
                    cv2.circle(frame_out, (int(pt[0]), int(pt[1])), 2, (0, 255, 255), -1)

        err_x, err_y = self._erreurs_norm(cx, cy, w, h)
        label = f"{espece} ({conf:.2f}) [SUIVI] | dA={self.taux_aire:+.2f}/s | err=({err_x:+.2f}, {err_y:+.2f})"
        self._annoter_cible(frame_out, x, y, bw, bh, cx, cy, label, (0, 220, 180))
        return True, err_x, err_y, aire / aire_image, frame_out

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
        if aire < 80.0:
            self._reset_suivi()
            return False, 0.0, 0.0, 0.0, frame_out

        x, y, bw, bh = cv2.boundingRect(c_max)
        cx, cy = x + bw // 2, y + bh // 2
        self.toutes_boites = [self._elargir_boite(x, y, bw, bh, w, h)]
        err_x, err_y = self._erreurs_norm(cx, cy, w, h)

        label = f"CIBLE HSV | err=({err_x:+.2f}, {err_y:+.2f}) | aire={int(aire)}"
        self._annoter_cible(frame_out, x, y, bw, bh, cx, cy, label, (0, 255, 0))
        return True, err_x, err_y, aire / aire_image, frame_out


class ControleurRaie:
    """Pilote automatique combinant guidage visuel et regulation 6-DDL."""

    def __init__(self):
        self.vision = DetecteurCibleVision()

        self.pid_vitesse = Pid(*P.PID_VITESSE)
        self.pid_cap = Pid(*P.PID_CAP)
        self.pid_profondeur = Pid(*P.PID_PROF)
        self.pid_roll = Pid(*P.PID_ROLL)

        self.mode_vision = True
        self.vitesse_cible = 0.55
        self.cap_cible = 0.0
        self.profondeur_cible = 1.8
        self.roll_cible = 0.0

    def reset(self):
        self.vision._reset_suivi()
        self.vision.gris_prec = None
        self.vision.compteur_frames = 0
        self.pid_vitesse.reset()
        self.pid_cap.reset()
        self.pid_profondeur.reset()
        self.pid_roll.reset()
        self.mode_vision = True
        self.vitesse_cible = 0.55
        self.cap_cible = 0.0
        self.profondeur_cible = 1.8
        self.roll_cible = 0.0

    def maj_consignes_vision(self, frame_bgr, etat_capteurs, dt):
        """Met a jour les consignes de cap, profondeur et vitesse depuis la camera."""
        trouvee, err_x, err_y, ratio_aire, frame_annotee = self.vision.analyser(frame_bgr, dt=dt)

        if not self.mode_vision:
            return frame_annotee

        yaw_mes = etat_capteurs["yaw"]
        prof_mes = etat_capteurs["profondeur"]

        if trouvee:
            err_x_pred = err_x + 0.20 * self.vision.vx_norm
            err_y_pred = err_y + 0.20 * self.vision.vy_norm

            self.cap_cible = (yaw_mes - 0.65 * err_x_pred + np.pi) % (2.0 * np.pi) - np.pi
            self.profondeur_cible = float(np.clip(
                prof_mes + 0.8 * err_y_pred, 0.3, P.PROFONDEUR_BASSIN_M - 0.4
            ))

            if ratio_aire > P.VISION_RATIO_AIRE_PROCHE or self.vision.taux_aire > 0.35:
                self.vitesse_cible = 0.20
            elif self.vision.taux_aire < -0.35:
                self.vitesse_cible = 0.75
            else:
                self.vitesse_cible = 0.55
        else:
            self.cap_cible = (self.cap_cible + 0.35 * dt + np.pi) % (2.0 * np.pi) - np.pi
            self.vitesse_cible = 0.35

        return frame_annotee

    def calculer_commandes(self, etat_capteurs, dt):
        """Calcule les commandes actionneurs : moteurs, elevons G/D, ballast."""
        if etat_capteurs["humidite"] > 70.0:
            return 0.0, 0.0, 0.35, 0.35, 0.0

        vx_mes = etat_capteurs["vx"]
        u_vit = self.pid_vitesse.calculer(self.vitesse_cible, vx_mes, dt)

        err_cap = (self.cap_cible - etat_capteurs["yaw"] + np.pi) % (2.0 * np.pi) - np.pi
        u_cap = self.pid_cap.calculer(self.cap_cible, etat_capteurs["yaw"], dt, erreur_forcee=err_cap)

        cmd_g = float(np.clip(u_vit + u_cap, -1.0, 1.0))
        cmd_d = float(np.clip(u_vit - u_cap, -1.0, 1.0))

        u_prof = self.pid_profondeur.calculer(self.profondeur_cible, etat_capteurs["profondeur"], dt)
        cible_ballast = float(np.clip(P.BALLAST_NEUTRE_ML + u_prof * 50.0, 0.0, 100.0))
        u_tangage = -u_prof * 0.35

        facteur_vitesse = float(np.clip(abs(vx_mes) / 0.4, 0.0, 1.0))
        self.roll_cible = float(np.clip(-0.75 * u_cap * facteur_vitesse, -0.45, 0.45))
        u_roulis = self.pid_roll.calculer(self.roll_cible, etat_capteurs.get("roll", 0.0), dt)

        cmd_elevon_g = float(np.clip(u_tangage + u_roulis, -0.45, 0.45))
        cmd_elevon_d = float(np.clip(u_tangage - u_roulis, -0.45, 0.45))

        return cmd_g, cmd_d, cmd_elevon_g, cmd_elevon_d, cible_ballast