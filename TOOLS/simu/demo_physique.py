"""Trace d'un essai en boucle ouverte (visuel). Les verifications automatiques sont dans tests/."""
import numpy as np
import matplotlib.pyplot as plt
import config as P
from sim.physique import Modele6DDL


def tracer_essai_boucle_ouverte():
    sim = Modele6DDL()
    dt = P.DT_PHYSIQUE_S
    temps, hist_z, hist_vx, hist_yaw = [], [], [], []

    for i in range(3000): 
        t = i * dt
        if t < 5.0:
            sim.step(0.5, 0.5, -0.05, -0.05, 70.0, dt)
        elif t < 10.0:
            sim.step(0.6, 0.3, 0.0, 0.0, 50.0, dt)
        else:
            sim.step(0.4, 0.4, 0.08, 0.08, 30.0, dt)

        temps.append(t)
        hist_z.append(sim.profondeur)
        hist_vx.append(sim.vel_body[0])
        hist_yaw.append(np.degrees(sim.att[2]))

    fig, axs = plt.subplots(3, 1, figsize=(9, 7), sharex=True)
    axs[0].plot(temps, hist_vx, "g-")
    axs[0].set_ylabel("Vitesse X (m/s)")
    axs[0].set_title("Validation en boucle ouverte - Modele 6-DDL")
    axs[0].grid(True)

    axs[1].plot(temps, hist_z, "c-")
    axs[1].invert_yaxis()
    axs[1].set_ylabel("Profondeur (m)")
    axs[1].grid(True)

    axs[2].plot(temps, hist_yaw, "m-")
    axs[2].set_ylabel("Cap / Yaw (deg)")
    axs[2].set_xlabel("Temps (s)")
    axs[2].grid(True)

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    tracer_essai_boucle_ouverte()