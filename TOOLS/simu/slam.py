import cv2
import numpy as np
import config as P


class SlamVisuelInertiel:
    """VIO monoculaire 3D (Matrice Essentielle + Keyframes + Fusion IMU/Profondimetre).

    Code identique simulation / Raspberry Pi 5 : aucune hypothese sur la profondeur du fond.
    """

    def __init__(self, taille_carte_px=450, emprise_carte_m=60.0, inclinaison_cam_deg=18.0):
        self.taille_px = taille_carte_px
        self.emprise_m = emprise_carte_m
        self.echelle_px_m = taille_carte_px / emprise_carte_m
        self.inclinaison_cam_rad = np.radians(inclinaison_cam_deg)

        # Contraste modere pour preserver les micro-textures du sable et des rochers
        self.clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
        self.noyau_dcp = cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11))

        # Etat Keyframe pour la triangulation 3D (parallaxe suffisante)
        self.gris_kf = None
        self.pts_kf = None
        self.pose_kf = np.array([0.0, 0.0], dtype=float)
        self.yaw_kf = 0.0
        self.prof_kf = None
        self.dt_kf = 0.0
        self.derniers_inliers = 0

        self.gris_prec = None
        self.pts_prec = None

        self.pos_est = np.array([0.0, 0.0], dtype=float)
        self.init_ok = False

        self.traj_est = []
        self.traj_reelle = []
        self.carte_exp_reelle = np.zeros((taille_carte_px, taille_carte_px), dtype=np.uint8)
        self.carte_exp_slam = np.zeros((taille_carte_px, taille_carte_px), dtype=np.uint8)

    def reset(self, pos_reelle_xy=None):
        self.gris_kf = None
        self.pts_kf = None
        self.prof_kf = None
        self.dt_kf = 0.0
        self.yaw_kf = 0.0
        self.derniers_inliers = 0
        self.gris_prec = None
        self.pts_prec = None
        if pos_reelle_xy is not None:
            self.pos_est = np.array(pos_reelle_xy[:2], dtype=float)
        else:
            self.pos_est = np.array([0.0, 0.0], dtype=float)
        self.pose_kf = self.pos_est.copy()
        self.traj_est.clear()
        self.traj_reelle.clear()
        self.carte_exp_reelle.fill(0)
        self.carte_exp_slam.fill(0)

    def _monde_vers_px(self, x, y):
        u = int(self.taille_px * 0.5 + x * self.echelle_px_m)
        v = int(self.taille_px * 0.5 - y * self.echelle_px_m)
        return (
            int(np.clip(u, 0, self.taille_px - 1)),
            int(np.clip(v, 0, self.taille_px - 1)),
        )

    def _pretraiter_dcp_clahe(self, frame_bgr):
        """Debrumage physique DCP + CLAHE + Water Mask assoupli pour garder le fond marin."""
        img_f = frame_bgr.astype(np.float32) / 255.0
        canal_min = np.min(img_f, axis=2)
        dark_channel = cv2.erode(canal_min, self.noyau_dcp)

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
        if not boites:
            return
        for b in boites:
            if b is None:
                continue
            bx, by, bbw, bbh = b[:4]
            x1, y1 = max(0, int(bx - 22)), max(0, int(by - 22))
            x2, y2 = min(w, int(bx + bbw + 22)), min(h, int(by + bbh + 22))
            masque[y1:y2, x1:x2] = 0

    def _detecter_amers(self, gris_clahe, masque_sol, w, h, boites_exclues):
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
        self.gris_prec = gris
        self.pts_prec = pts

    @staticmethod
    def _dessiner_reperes(frame, pts_kf_ok, pts_cur_ok):
        for (u1, v1), (u2, v2) in zip(pts_kf_ok, pts_cur_ok):
            iu1, iv1 = int(u1), int(v1)
            iu2, iv2 = int(u2), int(v2)
            cv2.rectangle(frame, (iu2 - 4, iv2 - 4), (iu2 + 4, iv2 + 4), (255, 220, 0), 1)
            cv2.circle(frame, (iu2, iv2), 1, (255, 255, 255), -1)
            if np.hypot(iu2 - iu1, iv2 - iv1) >= 1.5:
                cv2.line(frame, (iu1, iv1), (iu2, iv2), (255, 180, 0), 1)

    def maj(self, frame_bgr, etat_capteurs, pos_reelle_xyz, frame_visu=None, boites_exclues=None, dt=0.04):
        """Estime la pose 3D relative depuis la derniere Keyframe + fusion IMU/Profondimetre."""
        h, w = frame_bgr.shape[:2]
        fov_rad = np.radians(P.CAM_FOV_DEG)
        focale_px = (w * 0.5) / np.tan(fov_rad * 0.5)
        K = np.array([[focale_px, 0.0, w * 0.5], [0.0, focale_px, h * 0.5], [0.0, 0.0, 1.0]])

        if not self.init_ok:
            self.pos_est = np.array(pos_reelle_xyz[:2], dtype=float)
            self.init_ok = True

        gris, masque_sol = self._pretraiter_dcp_clahe(frame_bgr)
        frame_out = frame_visu if frame_visu is not None else frame_bgr.copy()

        yaw = etat_capteurs["yaw"]
        prof = etat_capteurs["profondeur"]
        vx_imu = etat_capteurs.get("vx", 0.0)
        dt_pas = max(1e-3, float(dt))
        self.dt_kf += dt_pas

        # 1) Propagation inertielle continue en temps simule
        self.pos_est[0] += np.cos(yaw) * vx_imu * dt_pas
        self.pos_est[1] += np.sin(yaw) * vx_imu * dt_pas

        if self.gris_kf is None or self.pts_kf is None or len(self.pts_kf) < 12:
            self._init_keyframe(gris, masque_sol, w, h, prof, yaw, boites_exclues)

        nb_inliers = 0
        if self.pts_kf is not None and len(self.pts_kf) >= 10:
            pts_cur, statut, _ = cv2.calcOpticalFlowPyrLK(
                self.gris_kf, gris, self.pts_kf, None, winSize=(21, 21), maxLevel=3
            )
            ok = (statut.flatten() == 1)

            if np.sum(ok) >= 10:
                uv_kf = self.pts_kf[ok].reshape(-1, 2)
                uv_cur = pts_cur[ok].reshape(-1, 2)

                # Exclut les points qui croisent un poisson ou l'eau vide
                garder = np.ones(len(uv_cur), dtype=bool)
                for i, (u_p, v_p) in enumerate(uv_cur):
                    iu, iv = int(np.clip(u_p, 0, w - 1)), int(np.clip(v_p, 0, h - 1))
                    if masque_sol[iv, iu] == 0:
                        garder[i] = False
                if boites_exclues:
                    for b in boites_exclues:
                        if b is None:
                            continue
                        bx, by, bbw, bbh = b[:4]
                        garder &= ~(
                            (uv_cur[:, 0] >= bx - 22) & (uv_cur[:, 0] <= bx + bbw + 22)
                            & (uv_cur[:, 1] >= by - 22) & (uv_cur[:, 1] <= by + bbh + 22)
                        )

                uv_kf = uv_kf[garder]
                uv_cur = uv_cur[garder]

                if len(uv_cur) >= 8:
                    parallaxe_px = float(np.median(np.linalg.norm(uv_cur - uv_kf, axis=1)))
                    dyaw = abs((yaw - self.yaw_kf + np.pi) % (2.0 * np.pi) - np.pi)
                    dist_imu = abs(vx_imu) * self.dt_kf

                    # 2) Correction visuelle 3D (hors rotation pure)
                    if parallaxe_px >= 6.0 and dyaw < np.radians(18.0) and abs(vx_imu) > 0.03:
                        E, mask_e = cv2.findEssentialMat(
                            uv_kf, uv_cur, K, method=cv2.RANSAC, prob=0.999, threshold=1.5
                        )
                        if E is not None and E.shape == (3, 3):
                            _, R_rel, t_vec, mask_pose = cv2.recoverPose(
                                E, uv_kf, uv_cur, K, mask=mask_e
                            )
                            inliers = (mask_pose.flatten() > 0)
                            nb_inliers = int(np.sum(inliers))

                            if nb_inliers >= 8:
                                tx_cam = float(t_vec[0, 0])
                                ty_cam = float(t_vec[1, 0])
                                tz_cam = float(t_vec[2, 0])

                                # Compensation de l'inclinaison camera vers le bas (18 deg)
                                ca = np.cos(self.inclinaison_cam_rad)
                                sa = np.sin(self.inclinaison_cam_rad)
                                dir_avant = tz_cam * ca + ty_cam * sa
                                dir_gauche = -tx_cam
                                dir_haut = -ty_cam * ca + tz_cam * sa

                                # Aligne le signe du vecteur camera sur le sens de propulsion IMU
                                if (vx_imu >= 0.0 and dir_avant < 0.0) or (vx_imu < 0.0 and dir_avant > 0.0):
                                    dir_avant = -dir_avant
                                    dir_gauche = -dir_gauche
                                    dir_haut = -dir_haut

                                dz_prof = -(prof - self.prof_kf)
                                if abs(dz_prof) > 0.25 and abs(dir_haut) > 0.65:
                                    echelle_m = abs(dz_prof / dir_haut)
                                else:
                                    echelle_m = dist_imu

                                echelle_m = float(np.clip(echelle_m, 0.0, max(0.05, dist_imu * 1.4)))
                                dx_robot = dir_avant * echelle_m
                                dy_robot = dir_gauche * echelle_m

                                yaw_moy = self.yaw_kf + 0.5 * ((yaw - self.yaw_kf + np.pi) % (2.0 * np.pi) - np.pi)
                                c, s = np.cos(yaw_moy), np.sin(yaw_moy)
                                pos_vio_x = self.pose_kf[0] + (c * dx_robot - s * dy_robot)
                                pos_vio_y = self.pose_kf[1] + (s * dx_robot + c * dy_robot)

                                # Fusion VIO 3D + odometrie inertielle
                                self.pos_est[0] = 0.75 * pos_vio_x + 0.25 * self.pos_est[0]
                                self.pos_est[1] = 0.75 * pos_vio_y + 0.25 * self.pos_est[1]
                                self.derniers_inliers = nb_inliers

                                self._dessiner_reperes(frame_out, uv_kf[inliers], uv_cur[inliers])

                    # Nouvelle Keyframe des que la parallaxe, la rotation ou le temps depasse le seuil
                    if parallaxe_px >= 32.0 or len(uv_cur) < 18 or self.dt_kf > 1.2 or dyaw >= np.radians(18.0):
                        self._init_keyframe(gris, masque_sol, w, h, prof, yaw, boites_exclues)
            else:
                self._init_keyframe(gris, masque_sol, w, h, prof, yaw, boites_exclues)
        else:
            self._init_keyframe(gris, masque_sol, w, h, prof, yaw, boites_exclues)

        inliers_aff = nb_inliers if nb_inliers > 0 else self.derniers_inliers
        cv2.putText(
            frame_out,
            f"VIO 3D: {inliers_aff} inliers",
            (w - 175, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (255, 220, 0),
            1,
        )

        self.traj_est.append(self.pos_est.copy())
        self.traj_reelle.append(np.array(pos_reelle_xyz[:2], dtype=float))
        if len(self.traj_est) > 1500:
            self.traj_est.pop(0)
            self.traj_reelle.pop(0)

        px_reel = self._monde_vers_px(pos_reelle_xyz[0], pos_reelle_xyz[1])
        px_est = self._monde_vers_px(self.pos_est[0], self.pos_est[1])
        cv2.circle(self.carte_exp_reelle, px_reel, 16, 90, -1)
        cv2.circle(self.carte_exp_slam, px_est, 16, 90, -1)

        erreur_m = float(np.linalg.norm(self.pos_est - np.array(pos_reelle_xyz[:2])))
        carte_reelle = self._dessiner_une_carte(
            self.traj_reelle,
            pos_reelle_xyz[:2],
            yaw,
            self.carte_exp_reelle,
            couleur=(0, 220, 80),
            titre=f"POSITION REELLE | X={pos_reelle_xyz[0]:+.1f}m Y={pos_reelle_xyz[1]:+.1f}m",
            sous_titre="Verite terrain simulateur",
        )
        carte_slam = self._dessiner_une_carte(
            self.traj_est,
            self.pos_est,
            yaw,
            self.carte_exp_slam,
            couleur=(255, 210, 0),
            titre=f"VIO 3D | Inliers={inliers_aff} | Derive={erreur_m:.2f}m",
            sous_titre=f"Estimee X={self.pos_est[0]:+.1f}m Y={self.pos_est[1]:+.1f}m",
        )
        return self.pos_est.copy(), carte_reelle, carte_slam, frame_out

    def _dessiner_une_carte(self, trajectoire, pos_xy, yaw, masque_exp, couleur, titre, sous_titre):
        img = np.zeros((self.taille_px, self.taille_px, 3), dtype=np.uint8)
        img[:, :] = (25, 18, 12)
        img[masque_exp > 0] = (65, 55, 30)

        pas_px = int(10.0 * self.echelle_px_m)
        for k in range(0, self.taille_px, max(1, pas_px)):
            cv2.line(img, (k, 0), (k, self.taille_px), (40, 35, 30), 1)
            cv2.line(img, (0, k), (self.taille_px, k), (40, 35, 30), 1)

        if len(trajectoire) >= 2:
            pts = np.array([self._monde_vers_px(p[0], p[1]) for p in trajectoire], dtype=np.int32)
            cv2.polylines(img, [pts], False, couleur, 2)

        p_cur = self._monde_vers_px(pos_xy[0], pos_xy[1])
        cv2.circle(img, p_cur, 5, couleur, -1)

        fleche = (
            int(p_cur[0] + 18 * np.cos(yaw)),
            int(p_cur[1] - 18 * np.sin(yaw)),
        )
        cv2.arrowedLine(img, p_cur, fleche, couleur, 2, tipLength=0.35)

        cv2.putText(img, titre, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 235, 235), 1)
        cv2.putText(img, sous_titre, (10, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.44, couleur, 1)
        return img