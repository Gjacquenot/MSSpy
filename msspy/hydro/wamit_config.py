"""Mass data of the WAMIT vessels, MSS ``HYDRO/vessels_wamit``."""

import numpy as np
from numpy.typing import ArrayLike

from ..library.constants import mssConstants
from ..library.kinematics import Smtrx


def _rigid_body(
    m: float, r_g: ArrayLike, R44: float, R55: float, R66: float
) -> np.ndarray:
    """Rigid-body mass matrix about the CO, as the upstream scripts build it."""
    xg, _, zg = r_g
    MRB_CO = np.diag([m, m, m, m * R44**2, m * R55**2, m * R66**2])
    MRB_CO[0, 4] = MRB_CO[4, 0] = m * zg
    MRB_CO[1, 3] = MRB_CO[3, 1] = -m * zg
    MRB_CO[2, 4] = MRB_CO[4, 2] = -m * xg
    return MRB_CO


def _fpso(rho: float, g: float) -> dict:
    xg, yg, zg = 0.0, 0.0, -1.0
    Lpp, B = 200.0, 44.0
    m = (97960.9 + 97961.0 + 97960.8) * rho / 3
    R44, R55, R66 = 0.37 * B, 0.27 * Lpp, 0.27 * Lpp
    T_p = 10.0
    return {
        "xg": xg,
        "yg": yg,
        "zg": zg,
        "Lpp": Lpp,
        "B": B,
        "C33": 8316.7 * rho * g,
        "C44": 0.77917e6 * rho * g,
        "C55": 0.24630e8 * rho * g,
        "m": m,
        "GM": 8.0,
        "R44": R44,
        "R55": R55,
        "R66": R66,
        "MRB_CO": _rigid_body(m, (xg, yg, zg), R44, R55, R66),
        "T_p": T_p,
        "w_p": 2 * np.pi / T_p,
        "A11": 7.748953e3 * rho,
        "A22": 6.286056e4 * rho,
        "A33": 1.256944e5 * rho,
        "A44": 9.235124e6 * rho,
        "A55": 3.335404e8 * rho,
        "A66": 1.415889e8 * rho,
    }


def _semisub(rho: float, g: float) -> dict:
    B44v = 1e10
    C33 = 973.14 * rho * g
    C44 = 0.20429e6 * rho * g
    C55 = 0.20429e6 * rho * g
    m = (50708.6 + 50713.5 + 50713.9) * rho / 3
    R44, R55, R66 = 33.0, 34.0, 37.5
    r_g = np.array([0, 0, -0.5])
    I_CO = m * np.diag([R44**2, R55**2, R66**2])
    M_RB = np.block([[m * np.eye(3), -m * Smtrx(r_g)], [m * Smtrx(r_g), I_CO]])

    T_p = 10.0
    w_p = 2 * np.pi / T_p
    Ix = I_CO[0, 0]
    A11, A22, A33 = 1.308480e4 * rho, 4.564919e4 * rho, 5.961171e4 * rho
    A44, A55, A66 = 6.960710e7 * rho, 6.107354e7 * rho, 4.975603e7 * rho
    B44 = 1.341632e3 * rho * w_p
    zeta_p = B44 / (2 * (Ix + A44) * w_p)
    zeta_v = B44v / (2 * (Ix + A44) * w_p)
    M_A = np.diag([A11, A22, A33, A44, A55, A66])
    M = M_RB + M_A

    T_surge, T_sway, T_yaw = 125.0, 155.0, 91.0
    return {
        "B44v": B44v,
        "C33": C33,
        "C44": C44,
        "C55": C55,
        "m": m,
        "GM": 4.0,
        "R44": R44,
        "R55": R55,
        "R66": R66,
        "xg": r_g[0],
        "yg": r_g[1],
        "zg": r_g[2],
        "r_g": r_g,
        "I_CO": I_CO,
        "M_RB": M_RB,
        "T_p": T_p,
        "w_p": w_p,
        "Ix": Ix,
        "A11": A11,
        "A22": A22,
        "A33": A33,
        "A44": A44,
        "A55": A55,
        "A66": A66,
        "B44": B44,
        "ratio": np.array(
            [
                A11 / m,
                A22 / m,
                A33 / m,
                A44 / I_CO[0, 0],
                A55 / I_CO[1, 1],
                A66 / I_CO[0, 0],
            ]
        ),
        "zeta_p": zeta_p,
        "zeta_v": zeta_v,
        "zeta_total": zeta_p + zeta_v,
        "M_A": M_A,
        "M": M,
        "T_surge": T_surge,
        "T_sway": T_sway,
        "T_yaw": T_yaw,
        "zeta_PD": 0.7,
        "w_surge": 2 * np.pi / T_surge,
        "w_sway": 2 * np.pi / T_sway,
        "w_yaw": 2 * np.pi / T_yaw,
        "GM_T": C44 / (m * g),
        "T_heave": 2 * np.pi * np.sqrt(M[2, 2] / C33),
        "T_roll": 2 * np.pi * np.sqrt(M[3, 3] / C44),
        "T_pitch": 2 * np.pi * np.sqrt(M[4, 4] / C55),
        "MRB_CO": _rigid_body(m, r_g, R44, R55, R66),
    }


def _tanker(rho: float, g: float) -> dict:
    m = rho * (92309.5 + 92313.2 + 92314.5) / 3
    xg, yg, zg = 3.93, 0.0, 2.5
    Lpp, B = 246.0, 46.0
    R44, R55, R66 = 0.37 * B, 0.26 * Lpp, 0.27 * Lpp
    return {
        "m": m,
        "xg": xg,
        "yg": yg,
        "zg": zg,
        "Lpp": Lpp,
        "B": B,
        "R44": R44,
        "R55": R55,
        "R66": R66,
        "MRB_CO": _rigid_body(m, (xg, yg, zg), R44, R55, R66),
        "C33": 10222 * rho * g,
        "C44": 0.92149e6 * rho * g,
        "C55": 0.43703e8 * rho * g,
        "A33": 1.893987e5,
        "A44": 9.348968e6,
        "A55": 5.659558e8,
    }


def config_parameters(vessel: str) -> dict:
    """The variables of ``config_parameters`` for "fpso", "semisub" or "tanker".

    Upstream has one script of that name per vessel. It prints ``MRB_CO`` as the
    text to paste into the WAMIT input file.

    MATLAB documentation
    --------------------
    From ``HYDRO/vessels_wamit/fpso_wamitData/config_parameters.m``:

    wamit FRC input files

    From ``HYDRO/vessels_wamit/semisub_wamitData/config_parameters.m``:

    viscous compensation

    From ``HYDRO/vessels_wamit/tanker_wamitData/config_parameters.m``:

    wamit FRC input files
    """
    scripts = {"fpso": _fpso, "semisub": _semisub, "tanker": _tanker}
    if vessel not in scripts:
        raise ValueError("vessel must be 'fpso', 'semisub' or 'tanker'")
    constant = mssConstants()
    data = scripts[vessel](constant.rho_water, constant.g)
    return data | {"rho": constant.rho_water, "g": constant.g}
