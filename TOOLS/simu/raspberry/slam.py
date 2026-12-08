import cv2
import numpy as np
import config as P
from raspberry.angles import angle_normalise


class SlamVisuelInertiel:
    """VIO monoculaire 3D (Matrice Essentielle + Keyframes + Fusion IMU/Profondimetre).

    Code identique simulation / Raspberry Pi 5 : aucune hypothese sur la profondeur du fond.
    Repere de depart : le robot demarre en (0, 0). N'utilise que la camera et les capteurs.
    """

    def __init__(self):
        self.inclinaison_cam_rad = np.radians(P.CAM_INCLINAISON_DEG)

        # Contraste modere pour preserver les micro-textures du sable et des rochers
        self.clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
        self.noyau_dcp = cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11))

        # Etat Keyframe pour la triangulation 3D (parallaxe suffisante)
        self.gris_kf = None
        self.pts_kf = None
        self.pose_kf = np.zeros(2, dtype=float)
        self.yaw_kf = 0.0
        self.prof_kf = None
        self.dt_kf = 0.0
        self.derniers_inliers = 0
        self.inliers_aff = 0

        self.pos_est = np.zeros(2, dtype=float)

    def reset(self):
        self.gris_kf = None
        self.pts_kf = None
        self.prof_kf = None
        self.dt_kf = 0.0
        self.yaw_kf = 0.0
        self.derniers_inliers = 0
        self.inliers_aff = 0
        self.pos_est = np.zeros(2, dtype=float)
        self.pose_kf = self.pos_est.copy()

    # ------------------------------------------------------------------ pretraitement image

    def _pretraiter_dcp_clahe(self, frame_bgr):
        """Debrumage (dark channel prior) + CLAHE. Le masque ecarte l'eau vide sans couper le fond marin."""
        img_f = frame_bgr.astype(np.float32) / 255.0
        canal_min = np.min(img_f, axis=2)
        dark_channel = cv2.erode(canal_min, self.noyau_dcp)

        # Lumiere ambiante de l'eau : moyenne des pixels les plus clairs du dark channel (top 1%)
        plat_dc = dark_channel.ravel()
        n_top = max(1, int(plat_dc.size * 0.01))
        idx_top = np.argpartition(plat_dc, -n_top)[-n_top:]
        lum_eau = np.maximum(np.max(img_f.reshape(-1, 3)[idx_top], axis=0), 0.15)

        dc_norm = cv2.erode(np.min(img_f / lum_eau, axis=2), self.noyau_dcp)
        transmission = np.clip(1.0 - 0.85 * dc_norm, 0.25, 1.0)

        debrumee = np.empty_like(img_f)
        for c in range(3):
            debrumee[:, :, c] = (img_f[:, :, c] - lum_eau[c]) / transmission + lum_eau[c]
        debrumee_u8 = np.clip(debrumee * 255.0, 0, 255).astype(np.uint8)

        gris_clahe = self.clahe.apply(cv2.cvtColor(debrumee_u8, cv2.COLOR_BGR2GRAY))

        # Seuil souple (percentile 15) : elimine seulement l'eau vide lointaine sans couper le fond
        seuil_trans = float(np.percentile(transmission, 15))
        masque_sol = (transmission >= max(0.26, seuil_trans)).astype(np.uint8) * 255
        return gris_clahe, masque_sol

    @staticmethod
    def _masquer_boites(masque, w, h, boites):
        """Annule le masque autour des rectangles (x, y, l, h) a ignorer."""
        m = P.SLAM_MARGE_BOITE_PX
        for bx, by, bbw, bbh in boites or []:
            x1, y1 = max(0, int(bx - m)), max(0, int(by - m))
            x2, y2 = min(w, int(bx + bbw + m)), min(h, int(by + bbh + m))
            masque[y1:y2, x1:x2] = 0

    # ------------------------------------------------------------------ keyframes

    def _detecter_amers(self, gris_clahe, masque_sol, w, h, boites_exclues):
        """Points d'interet repartis sur une grille 5x3 dans les 70% bas de l'image (le fond marin)."""
        masque = np.zeros_like(gris_clahe)
        y_debut = int(h * 0.30)
        masque[y_debut:h - 10, 10:w - 10] = 255
        masque = cv2.bitwise_and(masque, masque_sol)
        self._masquer_boites(masque, w, h, boites_exclues)

        tous_pts = []
        nb_cols, nb_rows = 5, 3
        pas_x = (w - 20) // nb_cols
        pas_y = (h - 10 - y_debut) // nb_rows
        for r in range(nb_rows):
            for c in range(nb_cols):
                x0, y0 = 10 + c * pas_x, y_debut + r * pas_y
                cell = np.zeros_like(masque)
                cell[y0:y0 + pas_y, x0:x0 + pas_x] = masque[y0:y0 + pas_y, x0:x0 + pas_x]
                pts = cv2.goodFeaturesToTrack(
                    gris_clahe, maxCorners=8, qualityLevel=0.008, minDistance=14, mask=cell
                )
                if pts is not None:
                    tous_pts.append(pts)
        return np.vstack(tous_pts) if tous_pts else None

    def _init_keyframe(self, gris, masque_sol, w, h, prof, yaw, boites_exclues):
        pts = self._detecter_amers(gris, masque_sol, w, h, boites_exclues)
        self.gris_kf = gris
        self.pts_kf = pts
        self.pose_kf = self.pos_est.copy()
        self.yaw_kf = yaw
        self.prof_kf = prof
        self.dt_kf = 0.0

    @staticmethod
    def _dessiner_reperes(frame, pts_kf_ok, pts_cur_ok):
        for (u1, v1), (u2, v2) in zip(pts_kf_ok, pts_cur_ok):
            iu1, iv1 = int(u1), int(v1)
            iu2, iv2 = int(u2), int(v2)
            cv2.rectangle(frame, (iu2 - 4, iv2 - 4), (iu2 + 4, iv2 + 4), (255, 220, 0), 1)
            cv2.circle(frame, (iu2, iv2), 1, (255, 255, 255), -1)
            if np.hypot(iu2 - iu1, iv2 - iv1) >= 1.5:
                cv2.line(frame, (iu1, iv1), (iu2, iv2), (255, 180, 0), 1)

    # ------------------------------------------------------------------ boucle principale

    def maj(self, frame_bgr, capteurs, boites_exclues=None, frame_visu=None, dt=0.04):
        """Estime la pose 2D depuis la derniere Keyframe + fusion IMU/Profondimetre.

        Retourne (pos_est_xy, frame_annotee).
        """
        h, w = frame_bgr.shape[:2]
        fov_rad = np.radians(P.CAM_FOV_DEG)
        focale_px = (w * 0.5) / np.tan(fov_rad * 0.5)
        K = np.array([[focale_px, 0.0, w * 0.5], [0.0, focale_px, h * 0.5], [0.0, 0.0, 1.0]])

        gris, masque_sol = self._pretraiter_dcp_clahe(frame_bgr)
        frame_out = frame_visu if frame_visu is not None else frame_bgr.copy()

        yaw = capteurs["yaw"]
        prof = capteurs["profondeur"]
        vx_imu = capteurs["vx"]
        dt_pas = max(1e-3, float(dt))
        self.dt_kf += dt_pas

        # 1) Propagation inertielle continue en temps simule
        self.pos_est[0] += np.cos(yaw) * vx_imu * dt_pas
        self.pos_est[1] += np.sin(yaw) * vx_imu * dt_pas

        if self.gris_kf is None or self.pts_kf is None or len(self.pts_kf) < 12:
            self._init_keyframe(gris, masque_sol, w, h, prof, yaw, boites_exclues)

        # 2) Suivi des points de la keyframe + correction visuelle
        nb_inliers = 0
        if self.pts_kf is not None and len(self.pts_kf) >= 10:
            pts_cur, statut, _ = cv2.calcOpticalFlowPyrLK(
                self.gris_kf, gris, self.pts_kf, None, winSize=(21, 21), maxLevel=3
            )
            ok = (statut.flatten() == 1)

            if np.sum(ok) >= 10:
                uv_kf = self.pts_kf[ok].reshape(-1, 2)
                uv_cur = pts_cur[ok].reshape(-1, 2)
                uv_kf, uv_cur = self._filtrer_points(uv_kf, uv_cur, masque_sol, w, h, boites_exclues)

                if len(uv_cur) >= 8:
                    parallaxe_px = float(np.median(np.linalg.norm(uv_cur - uv_kf, axis=1)))
                    dyaw = abs(angle_normalise(yaw - self.yaw_kf))
                    dist_imu = abs(vx_imu) * self.dt_kf

                    # Correction visuelle 3D (hors rotation pure : il faut de la parallaxe et du mouvement)
                    rotation_max = np.radians(P.SLAM_ROTATION_MAX_DEG)
                    if parallaxe_px >= P.SLAM_PARALLAXE_MIN_PX and dyaw < rotation_max and abs(vx_imu) > P.SLAM_VITESSE_MIN_MS:
                        nb_inliers = self._corriger_par_essentielle(
                            uv_kf, uv_cur, K, yaw, prof, vx_imu, dist_imu, frame_out
                        )

                    # Nouvelle Keyframe des que la parallaxe, la rotation ou le temps depasse le seuil
                    if (parallaxe_px >= P.SLAM_PARALLAXE_KEYFRAME_PX or len(uv_cur) < 18
                            or self.dt_kf > P.SLAM_DUREE_KEYFRAME_S or dyaw >= rotation_max):
                        self._init_keyframe(gris, masque_sol, w, h, prof, yaw, boites_exclues)
            else:
                self._init_keyframe(gris, masque_sol, w, h, prof, yaw, boites_exclues)
        else:
            self._init_keyframe(gris, masque_sol, w, h, prof, yaw, boites_exclues)

        self.inliers_aff = nb_inliers if nb_inliers > 0 else self.derniers_inliers
        cv2.putText(
            frame_out,
            f"VIO 3D: {self.inliers_aff} inliers",
            (w - 175, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (255, 220, 0),
            1,
        )
        return self.pos_est.copy(), frame_out

    @staticmethod
    def _filtrer_points(uv_kf, uv_cur, masque_sol, w, h, boites_exclues):
        """Exclut les points qui croisent un poisson ou l'eau vide."""
        garder = np.ones(len(uv_cur), dtype=bool)
        for i, (u_p, v_p) in enumerate(uv_cur):
            iu, iv = int(np.clip(u_p, 0, w - 1)), int(np.clip(v_p, 0, h - 1))
            if masque_sol[iv, iu] == 0:
                garder[i] = False
        m = P.SLAM_MARGE_BOITE_PX
        for bx, by, bbw, bbh in boites_exclues or []:
            garder &= ~(
                (uv_cur[:, 0] >= bx - m) & (uv_cur[:, 0] <= bx + bbw + m)
                & (uv_cur[:, 1] >= by - m) & (uv_cur[:, 1] <= by + bbh + m)
            )
        return uv_kf[garder], uv_cur[garder]

    def _corriger_par_essentielle(self, uv_kf, uv_cur, K, yaw, prof, vx_imu, dist_imu, frame_out):
        """Direction du deplacement par Matrice Essentielle, echelle par IMU/profondimetre.

        Corrige pos_est (fusion VIO / odometrie, poids SLAM_POIDS_VIO). Retourne le nombre d'inliers.
        """
        E, mask_e = cv2.findEssentialMat(uv_kf, uv_cur, K, method=cv2.RANSAC, prob=0.999, threshold=1.5)
        if E is None or E.shape != (3, 3):
            return 0

        _, R_rel, t_vec, mask_pose = cv2.recoverPose(E, uv_kf, uv_cur, K, mask=mask_e)
        inliers = (mask_pose.flatten() > 0)
        nb_inliers = int(np.sum(inliers))
        if nb_inliers < 8:
            return nb_inliers

        tx_cam = float(t_vec[0, 0])
        ty_cam = float(t_vec[1, 0])
        tz_cam = float(t_vec[2, 0])

        # Compensation de l'inclinaison camera vers le bas
        ca = np.cos(self.inclinaison_cam_rad)
        sa = np.sin(self.inclinaison_cam_rad)
        dir_avant = tz_cam * ca + ty_cam * sa
        dir_gauche = -tx_cam
        dir_haut = -ty_cam * ca + tz_cam * sa

        # La translation par Matrice Essentielle est connue au signe pres : on l'aligne sur le sens de poussee IMU
        if (vx_imu >= 0.0 and dir_avant < 0.0) or (vx_imu < 0.0 and dir_avant > 0.0):
            dir_avant = -dir_avant
            dir_gauche = -dir_gauche
            dir_haut = -dir_haut

        # Echelle metrique : par le profondimetre si le mouvement est assez vertical, sinon par l'IMU
        dz_prof = -(prof - self.prof_kf)
        if abs(dz_prof) > 0.25 and abs(dir_haut) > 0.65:
            echelle_m = abs(dz_prof / dir_haut)
        else:
            echelle_m = dist_imu

        echelle_m = float(np.clip(echelle_m, 0.0, max(0.05, dist_imu * P.SLAM_ECHELLE_MAX_FACTEUR)))
        dx_robot = dir_avant * echelle_m
        dy_robot = dir_gauche * echelle_m

        yaw_moy = self.yaw_kf + 0.5 * angle_normalise(yaw - self.yaw_kf)
        c, s = np.cos(yaw_moy), np.sin(yaw_moy)
        pos_vio_x = self.pose_kf[0] + (c * dx_robot - s * dy_robot)
        pos_vio_y = self.pose_kf[1] + (s * dx_robot + c * dy_robot)

        # Fusion VIO 3D + odometrie inertielle
        a = P.SLAM_POIDS_VIO
        self.pos_est[0] = a * pos_vio_x + (1.0 - a) * self.pos_est[0]
        self.pos_est[1] = a * pos_vio_y + (1.0 - a) * self.pos_est[1]
        self.derniers_inliers = nb_inliers

        self._dessiner_reperes(frame_out, uv_kf[inliers], uv_cur[inliers])
        return nb_inliers
