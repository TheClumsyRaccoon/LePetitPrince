import math
from pathlib import Path
import cv2
import numpy as np
from direct.showbase.ShowBase import ShowBase
from panda3d.core import (
    AmbientLight, DirectionalLight, Filename, Fog, PerspectiveLens,
    TexGenAttrib, Texture, TextureStage, Vec3, Vec4, WindowProperties
)
import config as P
from sim.chargement_glb import charger_glb, chargeur_ne_convertit_pas
from sim.formes_3d import creer_boite
from sim.poissons import BancPoissons

DOSSIER_ASSETS = Path(__file__).resolve().parent.parent / "assets"
COULEUR_EAU = (0.04, 0.26, 0.34)


class SceneSousMarine3D(ShowBase):
    """Scene Panda3D : bassin, relief, raie, poissons et deux vues (orbitale, ou camera embarquee dans le nez)."""

    def __init__(self):
        super().__init__()
        self.disableMouse()

        props = WindowProperties()
        props.setTitle("Le Petit Prince - Simulateur 3D")
        props.setSize(1280, 720)
        self.win.requestProperties(props)

        # Eau turbide : fond et brouillard de la couleur de l'eau
        self.setBackgroundColor(Vec4(*COULEUR_EAU, 1.0))
        brouillard = Fog("EauFog")
        brouillard.setColor(*COULEUR_EAU)
        brouillard.setExpDensity(P.TURBIDITE)
        self.render.setFog(brouillard)

        self._configurer_lumiere()
        self.convertir_y_up = self._detecter_conversion_y_up()
        self._construire_relief()
        self._construire_raie()
        self.banc = BancPoissons(self.render, self.loader, DOSSIER_ASSETS, self.convertir_y_up)
        self._configurer_camera_embarquee()

        # Vue externe : camera orbitale pilotee a la souris
        self.vue_embarquee = False
        self.cam_dist = 3.2
        self.cam_azimut = -140.0
        self.cam_elevation = 22.0
        self.souris_drag = False
        self.derniere_souris = (0, 0)

        self.accept("mouse1", self._debut_drag)
        self.accept("mouse1-up", self._fin_drag)
        self.accept("wheel_up", lambda: self._zoom(-0.3))
        self.accept("wheel_down", lambda: self._zoom(0.3))
        self.accept("v", self.basculer_camera)

    def basculer_camera(self):
        self.vue_embarquee = not self.vue_embarquee

    def _configurer_lumiere(self):
        amb = AmbientLight("ambiante")
        amb.setColor(Vec4(0.38, 0.48, 0.58, 1.0))
        self.render.setLight(self.render.attachNewNode(amb))

        soleil = DirectionalLight("soleil")
        soleil.setColor(Vec4(0.85, 0.92, 1.0, 1.0))
        np_soleil = self.render.attachNewNode(soleil)
        np_soleil.setHpr(35, -65, 0)
        self.render.setLight(np_soleil)

    def _detecter_conversion_y_up(self):
        """Les .glb sont en Y haut ; verifie si le chargeur les convertit en Z haut (voir chargement_glb.py)."""
        chemin_glb = DOSSIER_ASSETS / "monde" / "monde1.glb"
        if not chemin_glb.exists():
            return False
        a_convertir = chargeur_ne_convertit_pas(self.loader, chemin_glb)
        if a_convertir:
            print("[3D] Chargeur .glb sans conversion Y haut -> Z haut : rotation appliquee au terrain et aux poissons.")
        return a_convertir

    def _construire_relief(self):
        fond_z = -P.PROFONDEUR_BASSIN_M
        dossier_monde = DOSSIER_ASSETS / "monde"
        chemin_glb = dossier_monde / "monde1.glb"
        chemin_tex = dossier_monde / "monde1.png"

        if chemin_glb.exists():
            sol = charger_glb(self.loader, chemin_glb, self.convertir_y_up)
            sol.setTwoSided(True)

            # Mise a l'echelle du bassin, puis le point le plus bas du relief est pose sur le fond
            sol.setScale(40.0, 40.0, 22.0)
            p_min, p_max = sol.getTightBounds()

            sol.setPos(
                -(p_min.x + p_max.x) * 0.5,
                -(p_min.y + p_max.y) * 0.5,
                fond_z - p_min.z,
            )

            if chemin_tex.exists():
                sol.clearMaterial()
                sol.clearTexture()
                tex = self.loader.loadTexture(Filename.fromOsSpecific(str(chemin_tex)))
                tex.setWrapU(Texture.WMClamp)
                tex.setWrapV(Texture.WMClamp)
                tex.setMagfilter(Texture.FTLinearMipmapLinear)
                tex.setMinfilter(Texture.FTLinearMipmapLinear)

                # Texture plaquee en coordonnees monde (1 tuile = 60 m)
                ts = TextureStage.getDefault()
                sol.setTexGen(ts, TexGenAttrib.MWorldPosition)
                sol.setTexOffset(ts, 0.5, 0.5)
                sol.setTexScale(ts, 1.0 / 60.0, 1.0 / 60.0)
                sol.setTexture(ts, tex, 1)

            sol.reparentTo(self.render)
        else:
            sol = creer_boite("fond", 120.0, 120.0, 0.2, (0.55, 0.52, 0.38, 1.0))
            sol.setPos(0, 0, fond_z - 0.1)
            sol.reparentTo(self.render)

        surface = creer_boite("surface", 120.0, 120.0, 0.02, (0.45, 0.78, 0.95, 0.35))
        surface.setTransparency(True)
        surface.reparentTo(self.render)

    def _construire_raie(self):
        """Assemble la raie Mobula alignee sur +Y (axe avant natif Panda3D)."""
        self.robot_np = self.render.attachNewNode("RaieMobula")

        corps = creer_boite("corps", 0.22, 0.55, 0.14, (0.12, 0.18, 0.28, 1.0))
        corps.reparentTo(self.robot_np)

        nez = creer_boite("nez", 0.14, 0.12, 0.09, (0.95, 0.85, 0.20, 1.0))
        nez.setPos(0.0, 0.30, 0.0)
        nez.reparentTo(self.robot_np)

        aile_g = creer_boite("aile_g", 0.32, 0.38, 0.025, (0.18, 0.28, 0.42, 1.0))
        aile_g.setPos(-0.25, -0.02, 0.0)
        aile_g.setH(18)
        aile_g.reparentTo(self.robot_np)

        aile_d = creer_boite("aile_d", 0.32, 0.38, 0.025, (0.18, 0.28, 0.42, 1.0))
        aile_d.setPos(0.25, -0.02, 0.0)
        aile_d.setH(-18)
        aile_d.reparentTo(self.robot_np)

        self.elevon_g_np = self.robot_np.attachNewNode("pivot_elev_g")
        self.elevon_g_np.setPos(-0.22, -0.24, 0.0)
        eg_mesh = creer_boite("eg", 0.20, 0.10, 0.018, (0.95, 0.45, 0.10, 1.0))
        eg_mesh.setPos(0.0, -0.04, 0.0)
        eg_mesh.reparentTo(self.elevon_g_np)

        self.elevon_d_np = self.robot_np.attachNewNode("pivot_elev_d")
        self.elevon_d_np.setPos(0.22, -0.24, 0.0)
        ed_mesh = creer_boite("ed", 0.20, 0.10, 0.018, (0.95, 0.45, 0.10, 1.0))
        ed_mesh.setPos(0.0, -0.04, 0.0)
        ed_mesh.reparentTo(self.elevon_d_np)

        prop_g = creer_boite("prop_g", 0.06, 0.14, 0.06, (0.1, 0.1, 0.1, 1.0))
        prop_g.setPos(-0.18, -0.28, -0.05)
        prop_g.reparentTo(self.robot_np)

        prop_d = creer_boite("prop_d", 0.06, 0.14, 0.06, (0.1, 0.1, 0.1, 1.0))
        prop_d.setPos(0.18, -0.28, -0.05)
        prop_d.reparentTo(self.robot_np)

    def _configurer_camera_embarquee(self):
        """Cree une camera virtuelle hors-ecran fixee sur le nez de la raie (+Y)."""
        self.cam_w = P.CAM_LARGEUR
        self.cam_h = P.CAM_HAUTEUR
        self.tex_embarquee = Texture()
        self.buf_embarque = self.win.makeTextureBuffer(
            "CamEmbarquee", self.cam_w, self.cam_h, self.tex_embarquee, to_ram=True
        )
        self.buf_embarque.setClearColor(Vec4(*COULEUR_EAU, 1.0))
        self.buf_embarque.setSort(-100)

        self.cam_robot = self.makeCamera(self.buf_embarque)
        lens = PerspectiveLens()
        lens.setFov(P.CAM_FOV_DEG)
        lens.setNearFar(0.08, 40.0)
        self.cam_robot.node().setLens(lens)

        # Nez de la raie sur +Y, inclinee vers le fond marin
        self.cam_robot.reparentTo(self.robot_np)
        self.cam_robot.setPos(0.0, 0.36, 0.0)
        self.cam_robot.setHpr(0, -P.CAM_INCLINAISON_DEG, 0)

    def capturer_frame_bgr(self):
        """Extrait l'image de la camera virtuelle au format OpenCV (H, W, 3) BGR, avec la turbidite."""
        if not self.tex_embarquee.hasRamImage():
            return None

        data = self.tex_embarquee.getRamImage()
        arr = np.frombuffer(data, dtype=np.uint8)
        if arr.size != self.cam_w * self.cam_h * 4:
            return None

        img = arr.reshape((self.cam_h, self.cam_w, 4))
        frame = np.flipud(img[:, :, :3]).copy()

        # Turbidite : leger flou et voile bleu-vert, comme dans une eau reelle
        if P.TURBIDITE > 0.0:
            niveau = float(np.clip(P.TURBIDITE / 0.30, 0.0, 1.0))
            floue = cv2.GaussianBlur(frame, (5, 5), 0)
            frame = cv2.addWeighted(frame, 1.0 - 0.35 * niveau, floue, 0.35 * niveau, 0)
            voile = np.full_like(frame, (87, 66, 10), dtype=np.uint8)
            frame = cv2.addWeighted(frame, 1.0 - 0.15 * niveau, voile, 0.15 * niveau, 0)

        return frame

    def maj(self, sim, dt):
        self._maj_robot(sim)
        self.banc.avancer(dt)
        self._maj_camera(sim)

    def _maj_robot(self, sim):
        # Position et orientation de la raie (pitch > 0 = nez vers le haut ; -90 car le modele regarde vers +Y)
        self.robot_np.setPos(*sim.pos)
        roll_deg, pitch_deg, yaw_deg = np.degrees(sim.att)
        self.robot_np.setHpr(yaw_deg - 90.0, pitch_deg, roll_deg)

        # Orientation visuelle des elevons
        self.elevon_g_np.setP(-np.degrees(sim.elevon_g))
        self.elevon_d_np.setP(-np.degrees(sim.elevon_d))

    def _maj_camera(self, sim):
        if self.vue_embarquee:
            self.camera.reparentTo(self.robot_np)
            self.camera.setPos(0.0, 0.36, 0.04)
            self.camera.setHpr(0, 0, 0)
            return

        # Camera orbitale autour du robot
        self.camera.reparentTo(self.render)
        if self.souris_drag and self.mouseWatcherNode.hasMouse():
            mx = self.mouseWatcherNode.getMouseX()
            my = self.mouseWatcherNode.getMouseY()
            dx = mx - self.derniere_souris[0]
            dy = my - self.derniere_souris[1]
            self.cam_azimut -= dx * 120.0
            self.cam_elevation = float(np.clip(self.cam_elevation - dy * 90.0, -40.0, 85.0))
            self.derniere_souris = (mx, my)

        az = math.radians(self.cam_azimut)
        el = math.radians(self.cam_elevation)
        decalage = Vec3(
            self.cam_dist * math.cos(el) * math.cos(az),
            self.cam_dist * math.cos(el) * math.sin(az),
            self.cam_dist * math.sin(el)
        )
        cible_cam = Vec3(*sim.pos)
        self.camera.setPos(cible_cam + decalage)
        self.camera.lookAt(cible_cam)

    def _debut_drag(self):
        if self.mouseWatcherNode.hasMouse():
            self.souris_drag = True
            self.derniere_souris = (
                self.mouseWatcherNode.getMouseX(),
                self.mouseWatcherNode.getMouseY()
            )

    def _fin_drag(self):
        self.souris_drag = False

    def _zoom(self, delta):
        self.cam_dist = float(np.clip(self.cam_dist + delta, 1.0, 12.0))
