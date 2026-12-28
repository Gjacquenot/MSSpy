"""Closed-loop AUV simulations, ported from the MSS ``CRAFT/AUV/SIM*.m`` scripts.

Each function runs the loop of the script with the same name and returns a
dictionary of time histories, with one row per sample and angles in radians.
The menus of MATLAB become arguments, and the plots are left out.

The noise is drawn from ``rng``; pass a generator for repeatable results.
"""

import numpy as np

from .._simulation import records, time_vector
from ..gnc.utils import sat
from ..library.kinematics import ssa
from ..library.numerical_methods import rk4
from .auv import DSRV


def SIMdsrv(T_final: float = 1000, *, rng=None) -> dict:
    """Depth control of the DSRV, with a step from 10 to 200 m after 300 s.

    Fields: ``time``, ``x = [w, q, x, z, theta]``, ``delta_s``, ``theta_d`` and
    ``z_d``.
    """
    rng = np.random.default_rng() if rng is None else rng
    h = 0.05
    z_d, z_step = 0.0, 200
    z_int = theta_int = 0.0
    T_delta = 0.1
    delta_max = np.deg2rad(30)

    wnz = 1 * 0.01  # desired natural frequency in heave
    Kp_z, T_z = 0.01, 100
    Kp_theta, Ki_theta = 1.0, 0.1

    x = np.zeros(5)
    delta_s = 0.0
    data = records(time_vector(T_final, h), x=5, delta_s=1, theta_d=1, z_d=1)
    for i, t in enumerate(data["time"]):
        _, _, z, theta = (x[j] + 0.001 * rng.standard_normal() for j in (0, 1, 3, 4))

        z_ref = z_step if t > 300 else 10
        z_d = np.exp(-h * wnz) * z_d + (1 - np.exp(-h * wnz)) * z_ref

        theta_d = Kp_z * ((z - z_d) + (1 / T_z) * z_int)
        delta_PID = -Kp_theta * ssa(theta - theta_d) - Ki_theta * theta_int
        delta_c = sat(-delta_PID, delta_max)

        data["x"][i] = x
        data["delta_s"][i] = delta_s
        data["theta_d"][i] = theta_d
        data["z_d"][i] = z_d

        x = rk4(lambda x, u: DSRV(x, u)[0], h, x, delta_s)
        delta_s = delta_s + h * (delta_c - delta_s) / T_delta
        z_int = z_int + h * (z - z_d)
        theta_int = theta_int + h * ssa(theta - theta_d)
    return data
