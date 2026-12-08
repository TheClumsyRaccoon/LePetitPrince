"""PID avec anti-windup. Pur Python/math, style struct + fonctions : portage direct en pid.c.

Le terme D porte sur la MESURE (pas sur l'erreur) et il est filtre :
- pas de coup de derivee quand la consigne change par paliers (consignes du Raspberry a 25 Hz) ;
- le bruit du capteur n'est plus derive brutalement : il serait amplifie de 1/dt (x100 a 100 Hz).
"""
import math


class Pid:
    def __init__(self):
        self.kp = 0.0
        self.ki = 0.0
        self.kd = 0.0
        self.tau_d = 0.0           # constante de temps du filtre sur D [s] (0 = pas de filtre)
        self.sortie_min = 0.0
        self.sortie_max = 0.0
        self.angulaire = False     # mesure en radians : sa variation est ramenee dans [-pi, pi]
        self.integrale = 0.0       # cumul de l'erreur (terme I)
        self.mesure_prec = 0.0     # mesure a l'iteration precedente (terme D)
        self.derivee = 0.0         # derivee filtree de la mesure
        self.initialise = False    # faux tant qu'aucune mesure n'a ete vue (evite un pic de D au demarrage)


def borner(x, bas, haut):
    if x < bas:
        return bas
    if x > haut:
        return haut
    return x


def angle_normalise(angle):
    """Ramene un angle dans [-pi, pi[ (en C : fmodf + correction du signe)."""
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def pid_init(pid, kp, ki, kd, sortie_min, sortie_max, tau_d, angulaire=False):
    pid.kp = kp
    pid.ki = ki
    pid.kd = kd
    pid.tau_d = tau_d
    pid.sortie_min = sortie_min
    pid.sortie_max = sortie_max
    pid.angulaire = angulaire
    pid_reset(pid)


def pid_reset(pid):
    pid.integrale = 0.0
    pid.mesure_prec = 0.0
    pid.derivee = 0.0
    pid.initialise = False


def pid_calculer(pid, erreur, mesure, dt):
    """Un pas de PID. erreur = consigne - mesure (calculee par l'appelant), mesure sert au terme D."""
    if dt <= 0.0:
        return 0.0

    pid.integrale += erreur * dt

    # Anti-windup : le terme I ne depasse jamais la sortie, l'integrale est re-bornee en consequence
    terme_i = pid.ki * pid.integrale
    if pid.ki > 1e-6:
        if terme_i > pid.sortie_max:
            terme_i = pid.sortie_max
            pid.integrale = pid.sortie_max / pid.ki
        elif terme_i < pid.sortie_min:
            terme_i = pid.sortie_min
            pid.integrale = pid.sortie_min / pid.ki

    # Terme D : derivee de la mesure (signe moins : consigne constante => D = d(erreur)/dt), passe-bas 1er ordre
    if not pid.initialise:
        pid.mesure_prec = mesure
        pid.derivee = 0.0
        pid.initialise = True
    variation = mesure - pid.mesure_prec
    if pid.angulaire:
        variation = angle_normalise(variation)
    pid.mesure_prec = mesure
    alpha = dt / (pid.tau_d + dt)
    pid.derivee += alpha * (-variation / dt - pid.derivee)

    sortie = pid.kp * erreur + terme_i + pid.kd * pid.derivee
    return borner(sortie, pid.sortie_min, pid.sortie_max)
