"""Rejeu des images de tests/donnees dans la vision + le SLAM (non-regression)."""
import json
from pathlib import Path
import cv2
from raspberry.controleur import ControleurRaie
from raspberry.vision import DetecteurCibleVision
from raspberry.slam import SlamVisuelInertiel

DOSSIER = Path(__file__).resolve().parent / "donnees"
CHEMIN_REFERENCE = DOSSIER / "reference.json"


def rejouer(chemin_poids):
    """Rejoue les images et capteurs enregistres ; retourne une ligne de resultats par image."""
    donnees = json.loads((DOSSIER / "capteurs.json").read_text())
    dt = donnees["dt"]
    ctrl = ControleurRaie()
    ctrl.vision = DetecteurCibleVision(chemin_poids)
    slam = SlamVisuelInertiel()

    lignes = []
    for i, capteurs in enumerate(donnees["capteurs"]):
        capteurs = dict(capteurs, roll=0.0, pitch=0.0, humidite=45.0)
        frame = cv2.imread(str(DOSSIER / f"frame_{i:02d}.jpg"))
        annotee = ctrl.maj_guidage(frame.copy(), capteurs, dt)
        pos, _ = slam.maj(frame, capteurs, boites_exclues=ctrl.vision.boites_a_exclure(),
                          frame_visu=annotee, dt=dt)
        b = ctrl.vision.derniere_boite
        lignes.append({
            "cible": b is not None,
            "centre": [round(b.cx, 1), round(b.cy, 1)] if b else None,
            "consigne_cap": round(ctrl.consignes.cap, 4),
            "pos": [round(float(pos[0]), 4), round(float(pos[1]), 4)],
        })
    return lignes
