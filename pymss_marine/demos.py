"""The MSS demos (upstream: mssDemos).

Each demo returns the data that MATLAB plots, with angles in radians; the figures
are drawn by ``pymss_marine.plotting.examples``.
"""

import numpy as np
from scipy.linalg import expm

from .examples.maneuvering import exPullout, exTurnCircle, exZigZag
from .library.kinematics import Tquat, euler2q, eulerang, q2euler
from .library.numerical_methods import euler2
from .library.wave_spectra import waveSpectrum


def KinDemo() -> dict:
    """Euler-angle and quaternion kinematics for the same angular velocity.

    ``xdata`` holds [q, euler] from the Euler angles and ``qdata`` [q, euler]
    from the quaternion.
    """
    h, N = 0.05, 200
    euler0 = np.deg2rad([10, 5, 1])
    nu = np.sin(np.arange(N + 1) * h)[:, None] * [0.5, 0.1, -0.2]

    x = euler0.copy()
    xdata = np.zeros((N, 7))
    for i in range(N):
        xdata[i] = np.concatenate((euler2q(*x), x))
        J2 = eulerang(*x)[2]
        x = euler2(J2 @ nu[i], x, h)

    q = euler2q(*euler0)
    qdata = np.zeros((N, 7))
    for i in range(N):
        qdata[i] = np.concatenate((q, q2euler(q)))
        q = expm(Tquat(nu[i]) * h) @ q  # exact discretization
        q = q / np.linalg.norm(q)
    return {"t": h * np.arange(N), "xdata": xdata, "qdata": qdata}


def ManDemo(demo: int) -> dict:
    """Run exTurnCircle (1), exZigZag (2) or exPullout (3)."""
    demos = {1: exTurnCircle, 2: exZigZag, 3: exPullout}
    if demo not in demos:
        raise ValueError("demo must be 1, 2 or 3")
    return demos[demo]()


def StabDemo(maneuver: int, N: int = 6000) -> dict:
    """Stability of a ship after a yaw impulse at t = 100 s.

    ``maneuver`` 1 has no control (straight-line stability), 2 and 3 a PD heading
    controller that is critically damped or underdamped (directional stability),
    and 4 a PID controller (positional motion stability).
    """
    if maneuver not in (1, 2, 3, 4):
        raise ValueError("maneuver must be 1, 2, 3 or 4")
    h = 0.1
    K, T, uo = 0.185, 107.3, 5.0
    r = psi = x = y = delta = z = 0.0
    out = np.zeros((N + 1, 5))
    for i in range(N + 1):
        out[i] = r, psi, x, y, delta

        if maneuver == 1:
            delta = 0.0
        else:
            zeta = 0.1 if maneuver == 3 else 1.0
            wn = (7 if maneuver == 4 else 3) / T
            Kp = (T / K) * wn * wn
            Kd = (T / K) * (2 * zeta * wn + 1 / T)
            delta = -Kp * psi - Kd * r
            if maneuver == 4:
                delta -= Kp * wn / 10 * z
                z += h * psi

        w = 1 if i == 999 else 0  # impulse
        r += h * (-r + K * delta + w) / T
        psi += h * r
        x += h * uo * np.cos(psi)
        y += h * uo * np.sin(psi)
    names = ("r", "psi", "x", "y", "delta")
    data = {"t": h * np.arange(N + 1), **dict(zip(names, out.T, strict=True))}
    return data | {"maneuver": maneuver}


def WaveDemo() -> dict:
    """Modified Pierson-Moskowitz, JONSWAP and Torsethaugen spectra."""
    Hs, wmax, To = 10, 3.0, 5.0
    wo = 2 * np.pi / To
    w = 0.025 * np.arange(round(wmax / 0.025) + 1)
    return {
        "w": w,
        "Hs": Hs,
        "To": To,
        "S1": waveSpectrum(3, [Hs, To], w),
        "S2": waveSpectrum(7, [Hs, wo, 3.3], w),
        "S3": waveSpectrum(7, [Hs, wo, 2.0], w),
        "S4": waveSpectrum(8, [Hs, wo], w),
    }
