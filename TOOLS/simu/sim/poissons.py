import math
import numpy as np
import config as P
from sim.chargement_glb import charger_glb
from sim.formes_3d import creer_boite


class BancPoissons:
    """Banc de poissons aleatoires (modeles .glb de assets/) qui nagent librement dans le bassin."""

    def __init__(self, render, loader, dossier_assets, convertir_y_up=False):
        self.convertir_y_up = convertir_y_up
        self.rng = np.random.default_rng()
        self.poissons = []

        fichiers_glb = sorted(dossier_assets.glob("*.glb")) if dossier_assets.exists() else []
        # Entre 140 et 200 poissons, au moins un par fichier .glb
        nb_poissons = int(self.rng.integers(max(140, len(fichiers_glb)), max(200, len(fichiers_glb) + 5)))

        for idx in range(nb_poissons):
            racine = render.attachNewNode(f"Poisson_{idx}")

            if fichiers_glb:
                fichier = fichiers_glb[idx] if idx < len(fichiers_glb) else self.rng.choice(fichiers_glb)
                self._charger_modele(loader, racine, fichier)
            else:
                corps = creer_boite(f"p_corps_{idx}", 0.10, 0.34, 0.14, (1.0, 0.42, 0.05, 1.0))
                corps.reparentTo(racine)
                queue = creer_boite(f"p_queue_{idx}", 0.03, 0.12, 0.16, (1.0, 0.65, 0.10, 1.0))
                queue.setPos(0.0, -0.22, 0.0)
                queue.reparentTo(racine)

            pos = np.array([
                self.rng.uniform(-10.0, 12.0),
                self.rng.uniform(-10.0, 10.0),
                self.rng.uniform(-P.PROFONDEUR_BASSIN_M + 0.6, -0.6),
            ])
            cap = float(self.rng.uniform(-np.pi, np.pi))
            racine.setPos(*pos)
            racine.setHpr(np.degrees(cap) - 90.0, 0, 0)     # cap 0 = vers +X, alors que le modele nage vers +Y

            self.poissons.append({
                "np": racine,
                "pos": pos,
                "cap": cap,
                "vitesse": float(self.rng.uniform(0.35, 0.85)),
                "vitesse_cap": float(self.rng.uniform(-0.4, 0.4)),
                "vz": 0.0,
                "timer_virage": float(self.rng.uniform(1.0, 4.0)),
            })

        print(f"[3D] {len(self.poissons)} poissons charges depuis {len(fichiers_glb)} fichiers .glb")

    def _charger_modele(self, loader, racine, fichier):
        """Charge un .glb, le met a 30-55 cm de long et le centre sur la racine."""
        modele = charger_glb(loader, fichier, self.convertir_y_up)
        modele.reparentTo(racine)

        p_min, p_max = modele.getTightBounds()
        taille = p_max - p_min
        dim_max = max(taille.x, taille.y, taille.z, 1e-6)
        longueur_cible = float(self.rng.uniform(0.30, 0.55))
        echelle = longueur_cible / dim_max
        modele.setScale(echelle)
        centre = (p_min + p_max) * 0.5 * echelle
        modele.setPos(-centre)

        # Nez vers +Y (axe de nage) : cap releve par modele, sinon le plus long axe sur Y
        cap_deg = P.CAP_MODELES_POISSONS_DEG.get(fichier.stem)
        if cap_deg is None and taille.x > taille.y:
            cap_deg = 90.0
        if cap_deg is not None:
            modele.setH(cap_deg)

    def avancer(self, dt):
        z_min = -P.PROFONDEUR_BASSIN_M + 0.5
        z_max = -0.5
        two_pi = 2.0 * math.pi
        for p in self.poissons:
            p["timer_virage"] -= dt
            if p["timer_virage"] <= 0.0:
                p["vitesse_cap"] = float(self.rng.uniform(-0.7, 0.7))
                p["vitesse"] = float(self.rng.uniform(0.30, 0.90))
                p["vz"] = float(self.rng.uniform(-0.18, 0.18))
                p["timer_virage"] = float(self.rng.uniform(1.5, 4.5))

            # Hors de la zone de nage : demi-tour progressif vers le centre
            if abs(p["pos"][0]) > 15.0 or abs(p["pos"][1]) > 15.0:
                cap_centre = math.atan2(-p["pos"][1], -p["pos"][0])
                err = (cap_centre - p["cap"] + math.pi) % two_pi - math.pi
                p["vitesse_cap"] = float(np.clip(1.2 * err, -1.2, 1.2))

            p["cap"] = (p["cap"] + p["vitesse_cap"] * dt + math.pi) % two_pi - math.pi
            p["pos"][0] += p["vitesse"] * math.cos(p["cap"]) * dt
            p["pos"][1] += p["vitesse"] * math.sin(p["cap"]) * dt
            p["pos"][2] = float(np.clip(p["pos"][2] + p["vz"] * dt, z_min, z_max))

            # Le poisson incline le nez selon qu'il monte ou descend
            pitch_p = math.degrees(math.atan2(p["vz"], max(p["vitesse"], 0.1)))
            p["np"].setPos(*p["pos"])
            p["np"].setHpr(math.degrees(p["cap"]) - 90.0, pitch_p, 0.0)
