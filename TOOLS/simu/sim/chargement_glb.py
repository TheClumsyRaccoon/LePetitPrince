from pathlib import Path
from panda3d.core import Filename, NodePath


def charger_glb(loader, chemin, convertir_y_up=False):
    """Charge un .glb. glTF a l'axe Y vers le haut, Panda3D l'axe Z.

    Selon le chargeur installe (assimp natif, panda3d-gltf...), la conversion est faite ou non.
    Si elle ne l'est pas (convertir_y_up=True), on tourne le modele de 90 deg autour de X :
    (x, y, z) -> (x, -z, y). Le noeud retourne est libre de recevoir echelle, position et cap.
    """
    modele = loader.loadModel(Filename.fromOsSpecific(str(Path(chemin))))
    if not convertir_y_up:
        return modele

    racine = NodePath("glb_z_haut")
    rotation = racine.attachNewNode("rotation_y_up_vers_z_up")
    rotation.setP(90.0)
    modele.reparentTo(rotation)
    return racine


def chargeur_ne_convertit_pas(loader, chemin_champ_de_hauteur):
    """Vrai si le chargeur laisse les .glb en Y haut.

    Test sur le terrain : c'est un champ de hauteur plat, donc son axe le plus mince est la hauteur.
    Mince en Y (au lieu de Z) = modele non converti.
    """
    modele = loader.loadModel(Filename.fromOsSpecific(str(Path(chemin_champ_de_hauteur))))
    p_min, p_max = modele.getTightBounds()
    taille = p_max - p_min
    return bool(taille.y < taille.z)
