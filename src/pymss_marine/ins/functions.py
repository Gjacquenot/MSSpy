"""Functions ported from MSS ``INS/functions``."""

import numpy as np


def gravity(mu: float) -> float:
    """WGS-84 acceleration of gravity (m/s^2) at latitude ``mu`` (rad)."""
    s2 = np.sin(mu) ** 2
    return (
        9.7803253359
        * (1 + 0.001931852652458 * s2)
        / np.sqrt(1 - 0.006694379990141 * s2)
    )
