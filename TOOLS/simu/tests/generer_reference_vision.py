"""Regenere tests/donnees/reference.json : a lancer apres un changement VOULU du comportement vision/SLAM.

    python tests/generer_reference_vision.py        (depuis TOOLS/simu)
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as P
from tests.outils_vision import rejouer, CHEMIN_REFERENCE

reference = {"hsv": rejouer("inexistant.pt")}
if (Path(__file__).resolve().parent.parent / P.CHEMIN_POIDS_YOLO).exists():
    reference["yolo"] = rejouer(P.CHEMIN_POIDS_YOLO)
CHEMIN_REFERENCE.write_text(json.dumps(reference, indent=1))
print("Reference ecrite :", CHEMIN_REFERENCE, "|", ", ".join(f"{k} : {len(v)} images" for k, v in reference.items()))
