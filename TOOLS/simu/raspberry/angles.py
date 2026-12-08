import math


def angle_normalise(angle):
    """Ramene un angle dans [-pi, pi[."""
    return (angle + math.pi) % (2.0 * math.pi) - math.pi
