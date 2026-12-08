import cv2
import numpy as np
from direct.task import Task
from panda3d.core import ClockObject
import config as P
from sim.physique import Modele6DDL
from sim.capteurs import Capteurs
from sim.monde_3d import SceneSousMarine3D
from sim.cartes import CarteTrajectoire
from esp32.regulation import Regulation, Commandes, regulation_init, regulation_reset, regulation_calculer
from raspberry.controleur import ControleurRaie
from raspberry.slam import SlamVisuelInertiel

FENETRE_VISION = "Vision Embarquee - Le Petit Prince"
FENETRE_REELLE = "Position Reelle - Le Petit Prince"
FENETRE_SLAM = "Position SLAM - Le Petit Prince"


class Simulation:
    """Orchestrateur temps reel : monde simule (physique, capteurs, 3D) <-> robot (ESP32 + Raspberry)."""

    def __init__(self):
        self.clock = ClockObject.getGlobalClock()

        # Monde simule
        self.sim = Modele6DDL()
        self.capteurs = Capteurs(self.sim)
        self.scene = SceneSousMarine3D()

        # Robot : ne recoit que des mesures capteurs et des images
        self.regulation = Regulation()          # ESP32 : PID + mixage + securite fuite (100 Hz)
        regulation_init(self.regulation)
        self.commandes = Commandes()
        self.ctrl = ControleurRaie()            # Raspberry : guidage vers la cible (25 Hz)
        self.slam = SlamVisuelInertiel()        # Raspberry : VIO (25 Hz)
        self.origine_slam_xy = np.array(P.POSITION_DEPART_M[:2], dtype=float)

        # Affichage des cartes 2D (la carte reelle est de la verite terrain, pour comparaison)
        self.carte_reelle = CarteTrajectoire(P.CARTE_TAILLE_PX, P.CARTE_EMPRISE_M, (0, 220, 80))
        self.carte_slam = CarteTrajectoire(P.CARTE_TAILLE_PX, P.CARTE_EMPRISE_M, (255, 210, 0))

        # Cadences
        self.dt_phys = P.DT_PHYSIQUE_S          # 200 Hz
        self.dt_ctrl = 1.0 / P.FREQ_CTRL_HZ     # 100 Hz
        self.dt_vision = 1.0 / P.FREQ_VISION_HZ  # 25 Hz
        self.pas_par_ctrl = max(1, round(self.dt_ctrl / self.dt_phys))

        # Etat interne de la boucle
        self.accum_phys = 0.0
        self.accum_vision = 0.0
        self.n_pas = 0
        self.humidite_sim = P.HUMIDITE_NORMALE_HR
        self.capteurs_bruites = P.CAPTEURS_BRUITES
        self.frame_annotee = np.zeros((P.CAM_HAUTEUR, P.CAM_LARGEUR, 3), dtype=np.uint8)

        # Etat du dernier tour : la vision et le SLAM travaillent sur l'image rendue a cet instant
        self.capteurs_prec = self.lire_capteurs(self.dt_ctrl)
        self.pos_prec = self.sim.pos.copy()

        self._configurer_raccourcis()
        cv2.namedWindow(FENETRE_VISION, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(FENETRE_VISION, 960, 540)

    def _configurer_raccourcis(self):
        self.scene.accept("m", self.basculer_mode_vision)
        self.scene.accept("f", self.basculer_fuite)
        self.scene.accept("b", self.basculer_bruit_capteurs)
        self.scene.accept("r", self.reinitialiser)

    def basculer_mode_vision(self):
        self.ctrl.mode_vision = not self.ctrl.mode_vision
        etat_str = "VISION AUTONOME" if self.ctrl.mode_vision else "CONSIGNES FIXES"
        print(f"[SIMU] Mode de pilotage : {etat_str}")

    def basculer_fuite(self):
        if self.humidite_sim < P.SEUIL_FUITE_HR:
            self.humidite_sim = P.HUMIDITE_FUITE_HR
        else:
            self.humidite_sim = P.HUMIDITE_NORMALE_HR
        print(f"[SIMU] Humidite interne simulee : {self.humidite_sim:.0f} %HR")

    def basculer_bruit_capteurs(self):
        self.capteurs_bruites = not self.capteurs_bruites
        etat_str = "ACTIF (IMU + MS5837 bruites)" if self.capteurs_bruites else "DESACTIVE (verite terrain)"
        print(f"[SIMU] Bruit capteurs : {etat_str}")

    def reinitialiser(self):
        self.sim.reset()
        self.capteurs.reset()
        regulation_reset(self.regulation)
        self.commandes = Commandes()
        self.ctrl.reset()
        self.slam.reset()
        self.carte_reelle.reset()
        self.carte_slam.reset()
        self.accum_phys = 0.0
        self.accum_vision = 0.0
        self.n_pas = 0
        self.humidite_sim = P.HUMIDITE_NORMALE_HR
        self.capteurs_prec = self.lire_capteurs(self.dt_ctrl)
        self.pos_prec = self.sim.pos.copy()
        self.frame_annotee = np.zeros((P.CAM_HAUTEUR, P.CAM_LARGEUR, 3), dtype=np.uint8)
        print("[SIMU] Simulation, consignes et actionneurs reinitialises.")

    def lire_capteurs(self, dt):
        return self.capteurs.lire(dt, self.capteurs_bruites, self.humidite_sim)

    def _incruster_data(self, frame):
        # Bandeau de debug : affiche aussi des valeurs vraies du simulateur
        mode_txt = "AUTO (VISION)" if self.ctrl.mode_vision else "MANUEL (FIXE)"
        bruit_txt = "IMU:BRUIT" if self.capteurs_bruites else "IMU:IDEAL"
        cv2.putText(
            frame,
            f"{mode_txt} [{bruit_txt}] | Prof: {self.sim.profondeur:.2f}m (cible {self.ctrl.consignes.profondeur:.2f}m)",
            (10, P.CAM_HAUTEUR - 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
        )
        cv2.putText(
            frame,
            f"Vit: {self.sim.vel_body[0]:.2f}m/s | Cap: {np.degrees(self.sim.att[2]):.0f} deg | Bal: {self.sim.ballast_ml:.0f}mL",
            (10, P.CAM_HAUTEUR - 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (200, 255, 200),
            1,
        )

    def _maj_cartes(self, pos_est):
        """Cartes 2D : position reelle (verite terrain) a gauche, estimation du SLAM a droite."""
        pos_reelle = self.pos_prec
        yaw = self.capteurs_prec["yaw"]
        # Le SLAM compte depuis (0, 0) ; on le recale sur le point de depart connu, pour l'affichage seulement
        pos_est = pos_est + self.origine_slam_xy
        self.carte_reelle.ajouter(pos_reelle[:2])
        self.carte_slam.ajouter(pos_est)

        derive_m = float(np.linalg.norm(pos_est - pos_reelle[:2]))
        carte_reelle = self.carte_reelle.dessiner(
            yaw,
            f"POSITION REELLE | X={pos_reelle[0]:+.1f}m Y={pos_reelle[1]:+.1f}m",
            "Verite terrain simulateur",
        )
        carte_slam = self.carte_slam.dessiner(
            yaw,
            f"VIO 3D | Inliers={self.slam.inliers_aff} | Derive={derive_m:.2f}m",
            f"Estimee X={pos_est[0]:+.1f}m Y={pos_est[1]:+.1f}m",
        )
        return carte_reelle, carte_slam

    def _boucle_physique_controle(self, dt):
        """Physique a 200 Hz, regulation PID + mixage a 100 Hz."""
        self.accum_phys += dt
        while self.accum_phys >= self.dt_phys:
            if self.n_pas % self.pas_par_ctrl == 0:
                regulation_calculer(
                    self.regulation, self.ctrl.consignes, self.lire_capteurs(self.dt_ctrl), self.dt_ctrl, self.commandes
                )

            cmd = self.commandes
            self.sim.step(
                cmd.moteur_g, cmd.moteur_d, cmd.elevon_g, cmd.elevon_d, cmd.ballast_ml, self.dt_phys
            )
            self.accum_phys -= self.dt_phys
            self.n_pas += 1

    def _boucle_vision_slam(self, dt):
        """Guidage visuel + SLAM a 25 Hz, sur l'image rendue au tour precedent."""
        self.accum_vision += dt
        if self.accum_vision < self.dt_vision:
            return

        dt_vis = self.accum_vision
        self.accum_vision = 0.0

        frame_bgr = self.scene.capturer_frame_bgr()
        if frame_bgr is None:
            return

        frame_annotee = self.ctrl.maj_guidage(frame_bgr, self.capteurs_prec, dt_vis)
        pos_est, self.frame_annotee = self.slam.maj(
            frame_bgr,
            self.capteurs_prec,
            boites_exclues=self.ctrl.vision.boites_a_exclure(),
            frame_visu=frame_annotee,
            dt=dt_vis,
        )
        carte_reelle, carte_slam = self._maj_cartes(pos_est)

        self._incruster_data(self.frame_annotee)
        cv2.imshow(FENETRE_VISION, self.frame_annotee)
        cv2.imshow(FENETRE_REELLE, carte_reelle)
        cv2.imshow(FENETRE_SLAM, carte_slam)

    def _lire_clavier_opencv(self):
        """Raccourcis depuis les fenetres OpenCV. Retourne False pour quitter."""
        touche = cv2.waitKey(1) & 0xFF
        if touche in (ord("q"), 27):
            return False
        elif touche == ord("m"):
            self.basculer_mode_vision()
        elif touche == ord("b"):
            self.basculer_bruit_capteurs()
        elif touche == ord("f"):
            self.basculer_fuite()
        elif touche == ord("r"):
            self.reinitialiser()
        elif touche == ord("v"):
            self.scene.basculer_camera()
        return True

    def _pas_simulation(self, task):
        dt = min(self.clock.getDt(), 0.05)

        self._boucle_physique_controle(dt)
        self._boucle_vision_slam(dt)

        # On memorise l'etat et on rend la 3D : l'image servira a la vision au prochain tour
        self.capteurs_prec = self.lire_capteurs(dt)
        self.pos_prec = self.sim.pos.copy()
        self.scene.maj(self.sim, dt)

        if not self._lire_clavier_opencv():
            cv2.destroyAllWindows()
            self.scene.userExit()
            return Task.done
        return Task.cont

    def lancer(self):
        print("=== Simulateur 3D 6-DDL — Le Petit Prince ===")
        print("  Souris (clic gauche + glisser / molette) : camera orbitale / zoom")
        print("  [V] : basculer vue externe / vue nez embarquee")
        print("  [M] : basculer mode Vision Autonome / Consigne Fixe")
        print("  [B] : activer/desactiver le bruit capteurs (IMU + MS5837)")
        print("  [F] : simuler une fuite d'eau (>70% HR)")
        print("  [R] : reinitialiser la simulation")
        print("  [Q] (fenetre OpenCV) : quitter")

        self.scene.taskMgr.add(self._pas_simulation, "boucle_simulation")
        self.scene.run()


if __name__ == "__main__":
    Simulation().lancer()
