"""Garde-fous d'architecture : verifies sur le code source, sans l'executer."""
import ast
import unittest
from pathlib import Path

RACINE = Path(__file__).resolve().parent.parent


def modules_importes(dossier):
    """{fichier: ensemble des modules racines importes} pour un sous-dossier de TOOLS/simu."""
    res = {}
    for chemin in (RACINE / dossier).glob("*.py"):
        racines = set()
        for n in ast.walk(ast.parse(chemin.read_text(encoding="utf-8"))):
            if isinstance(n, ast.Import):
                racines |= {a.name.split(".")[0] for a in n.names}
            elif isinstance(n, ast.ImportFrom) and n.level == 0:
                racines.add(n.module.split(".")[0])
        res[chemin.name] = racines
    return res


class TestArchitecture(unittest.TestCase):
    def test_robot_ne_depend_pas_du_simulateur(self):
        # Seule porte de la verite terrain vers le robot : sim/capteurs.py, appelee par main.py
        for dossier in ("esp32", "raspberry"):
            for fichier, mods in modules_importes(dossier).items():
                self.assertNotIn("sim", mods, f"{dossier}/{fichier} importe sim")

    def test_esp32_reste_portable_en_c(self):
        autorises = {"config", "esp32", "math"}
        for fichier, mods in modules_importes("esp32").items():
            self.assertLessEqual(mods, autorises, f"esp32/{fichier} : imports non portables {mods - autorises}")

    def test_pas_de_verite_terrain_cote_robot(self):
        interdits = ("vel_body", "courant_marin", ".att[", ".pos[")
        for dossier in ("esp32", "raspberry"):
            for chemin in (RACINE / dossier).glob("*.py"):
                texte = chemin.read_text(encoding="utf-8")
                for mot in interdits:
                    self.assertNotIn(mot, texte, f"{dossier}/{chemin.name} lit '{mot}'")


if __name__ == "__main__":
    unittest.main()
