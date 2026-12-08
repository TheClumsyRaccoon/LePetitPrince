"""Regulation bas niveau (ESP32-S3) : 4 PID + mixage + securite fuite. Style struct + fonctions : portage direct en control.c.

Entrees  : consignes recues du Raspberry (vitesse, cap, profondeur) + mesures capteurs (jamais la verite terrain).
Sorties  : propulseurs G/D [-1;1], elevons G/D [rad], ballast [mL].
"""
import config as P
from esp32.pid import Pid, pid_init, pid_reset, pid_calculer, borner, angle_normalise


class Consignes:
    """Message Raspberry -> ESP32 (liaison serie)."""
    def __init__(self):
        self.vitesse = P.VITESSE_CIBLE_INIT_MS     # m/s
        self.cap = 0.0                             # rad
        self.profondeur = P.PROFONDEUR_CIBLE_INIT_M  # m


class Commandes:
    def __init__(self):
        self.moteur_g = 0.0
        self.moteur_d = 0.0
        self.elevon_g = 0.0
        self.elevon_d = 0.0
        self.ballast_ml = P.BALLAST_NEUTRE_ML


class Regulation:
    def __init__(self):
        self.pid_vitesse = Pid()
        self.pid_cap = Pid()
        self.pid_profondeur = Pid()
        self.pid_roll = Pid()
        self.roll_cible = 0.0


def regulation_init(reg):
    pid_init(reg.pid_vitesse, *P.PID_VITESSE, P.PID_FILTRE_D_S)
    pid_init(reg.pid_cap, *P.PID_CAP, P.PID_FILTRE_D_S, angulaire=True)
    pid_init(reg.pid_profondeur, *P.PID_PROF, P.PID_FILTRE_D_S)
    pid_init(reg.pid_roll, *P.PID_ROLL, P.PID_FILTRE_D_S)
    reg.roll_cible = 0.0


def regulation_reset(reg):
    pid_reset(reg.pid_vitesse)
    pid_reset(reg.pid_cap)
    pid_reset(reg.pid_profondeur)
    pid_reset(reg.pid_roll)
    reg.roll_cible = 0.0


def regulation_calculer(reg, consignes, capteurs, dt, cmd):
    """Calcule les commandes actionneurs a 100 Hz. capteurs : dict roll, yaw, profondeur, vx, humidite."""
    # Securite fuite : prioritaire, geree ici pour fonctionner meme si le Raspberry ne repond plus
    if capteurs["humidite"] > P.SEUIL_FUITE_HR:
        commandes_securite_fuite(cmd)
        return

    vx = capteurs["vx"]
    u_vit = pid_calculer(reg.pid_vitesse, consignes.vitesse - vx, vx, dt)

    # Le cap est un angle : l'erreur est ramenee dans [-pi, pi] avant le PID
    err_cap = angle_normalise(consignes.cap - capteurs["yaw"])
    u_cap = pid_calculer(reg.pid_cap, err_cap, capteurs["yaw"], dt)

    prof = capteurs["profondeur"]
    u_prof = pid_calculer(reg.pid_profondeur, consignes.profondeur - prof, prof, dt)

    # Roulis de virage : proportionnel au virage demande, nul a l'arret (elevons inefficaces)
    facteur_vitesse = borner(abs(vx) / P.VITESSE_REF_ROULIS_MS, 0.0, 1.0)
    reg.roll_cible = borner(-P.GAIN_ROLL_VIRAGE * u_cap * facteur_vitesse,
                            -P.ROLL_CIBLE_MAX_RAD, P.ROLL_CIBLE_MAX_RAD)
    u_roulis = pid_calculer(reg.pid_roll, reg.roll_cible - capteurs["roll"], capteurs["roll"], dt)

    mixage_actionneurs(u_vit, u_cap, u_prof, u_roulis, cmd)


def mixage_actionneurs(u_vit, u_cap, u_prof, u_roulis, cmd):
    # Propulseurs : vitesse commune + poussee differentielle pour le cap
    cmd.moteur_g = borner(u_vit + u_cap, -1.0, 1.0)
    cmd.moteur_d = borner(u_vit - u_cap, -1.0, 1.0)

    # Profondeur : ballast (lent) + elevons en tangage (rapide, nez vers le bas pour plonger)
    cmd.ballast_ml = borner(P.BALLAST_NEUTRE_ML + u_prof * P.BALLAST_GAIN_ML,
                            0.0, P.BALLAST_CAPACITE_ML)
    u_tangage = -u_prof * P.GAIN_TANGAGE_ELEVON

    # Elevons : tangage commun + roulis differentiel
    cmd.elevon_g = borner(u_tangage + u_roulis, -P.ELEVON_CMD_MAX_RAD, P.ELEVON_CMD_MAX_RAD)
    cmd.elevon_d = borner(u_tangage - u_roulis, -P.ELEVON_CMD_MAX_RAD, P.ELEVON_CMD_MAX_RAD)


def commandes_securite_fuite(cmd):
    """Repli en cas de fuite : propulseurs coupes, elevons cabres, ballast vide pour remonter."""
    cmd.moteur_g = 0.0
    cmd.moteur_d = 0.0
    cmd.elevon_g = P.ELEVONS_FUITE_CMD
    cmd.elevon_d = P.ELEVONS_FUITE_CMD
    cmd.ballast_ml = 0.0
