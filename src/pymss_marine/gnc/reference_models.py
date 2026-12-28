"""Reference models and observers ported from MSS ``GNC``."""

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..library.kinematics import ssa
from .utils import satlim

Array = NDArray[np.float64]


def refModel(
    x_d: float,
    v_d: float,
    a_d: float,
    x_ref: float,
    v_max: float,
    zeta_d: float,
    w_d: float,
    h: float,
    eulerAngle: bool,
) -> tuple[float, float, float]:
    """Third-order position, velocity and acceleration reference model.

    Set ``eulerAngle`` when the states are angles, to wrap the error.
    """
    e_x = ssa(x_d - x_ref) if eulerAngle else x_d - x_ref
    a_d_dot = (
        -(w_d**3) * e_x - (2 * zeta_d + 1) * w_d**2 * v_d - (2 * zeta_d + 1) * w_d * a_d
    )
    x_d = x_d + h * v_d
    v_d = v_d + h * a_d
    a_d = a_d + h * a_d_dot
    if abs(v_d) > v_max:
        v_d = np.sign(v_d) * v_max
    if (v_d == v_max and a_d > 0) or (v_d == -v_max and a_d < 0):
        a_d = 0.0
    return float(x_d), float(v_d), float(a_d)


def refModelPolyExp(
    t: ArrayLike,
    t_max: float,
    x_start: float,
    x_final: float,
    method: str,
    alpha: float = 3.0,
) -> Array:
    """Smooth transition from ``x_start`` to ``x_final`` over ``t_max`` seconds."""
    tau = satlim(t, 0, t_max) / t_max
    if method == "exponential":
        if alpha < 3:
            raise ValueError("alpha must be at least 3 for the exponential method")
        factor = 1 - np.exp(-alpha * tau**2)
    elif method == "cubic":
        factor = 3 * tau**2 - 2 * tau**3
    elif method == "quintic":
        factor = 10 * tau**3 - 15 * tau**4 + 6 * tau**5
    else:
        raise ValueError("method must be 'exponential', 'cubic' or 'quintic'")
    return x_start + (x_final - x_start) * factor


def LOSobserver(
    LOSangle: float, LOSrate: float, LOScommand: float, h: float, K_f: float
) -> tuple[float, float]:
    """Observer for the LOS angle and its rate. Return ``(LOSangle, LOSrate)``."""
    if K_f <= 0:
        raise ValueError("K_f must be positive")
    w_n = K_f + np.sqrt(K_f)
    rate_dot = w_n**2 * ssa(LOScommand - LOSangle) - 2 * w_n * LOSrate
    return float(LOSangle + h * LOSrate), float(LOSrate + h * rate_dot)
