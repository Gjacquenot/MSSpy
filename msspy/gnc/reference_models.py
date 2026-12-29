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

    MATLAB documentation
    --------------------
    From ``GNC/refModel.m``:

    Position, velocity and acceleration reference model based on the method
    by Fossen (2027, Chapter 12.1.1).

    Inputs:
      x_d: current desired position at time t_k
      v_d: current desired velocity at time t_k
      a_d: current desired acceleration at time t_k
      x_ref: commanded position
      v_max: maximum velocity
      zeta_d: desired relative damping factor
      w_d: desired natural frequency (rad/s)
      h: sampling time (s)
      eulerAngle: 1 if x_d is an Euler angle, 0 else

    Outputs:
      x_d: desired position at time: t_k+1 = t_k + h
      v_d: desired velocity at time: t_k+1 = t_k + h
      a_d: desired acceleration at time: t_k+1 = t_k + h

    Original author: Thor I. Fossen
    Date:      2024-02-05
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
    """Smooth transition from ``x_start`` to ``x_final`` over ``t_max`` seconds.

    MATLAB documentation
    --------------------
    From ``GNC/refModelPolyExp.m``:

    Computes the transition from x_start to x_final over time t_max using
    one of three methods: 'exponential', 'cubic', or 'quintic'.

    INPUTS:
      t       - Current time, scalar or vector
      t_max   - Positive transition duration
      x_start - Starting value
      x_final - Final value
      method  - Transition method: 'exponential', 'cubic', or 'quintic'
      alpha   - (Optional) Convergence rate for exponential method, alpha >= 3.0.
                If not specified, the exponential method uses alpha = 3.0

    OUTPUT:
      x       - The transitioned value at time t

    Example usage:
      z_start = 0; z_final = 10; t_final = 20; t_dive = 40;

      Desired depth z_d at time t
      z_d = refModelPolyExp((t - t_dive), t_final, z_start, z_final, 'exponential', 5);
      z_d = refModelPolyExp((t - t_dive), t_final, z_start, z_final, 'exponential');
      z_d = refModelPolyExp((t - t_dive), t_final, z_start, z_final, 'cubic');
      z_d = refModelPolyExp((t - t_dive), t_final, z_start, z_final, 'quintic');

    Original author: Thor I. Fossen
    Date: 2024-11-23
    Revisions:
    """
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
    """Observer for the LOS angle and its rate. Return ``(LOSangle, LOSrate)``.

    MATLAB documentation
    --------------------
    From ``GNC/LOSobserver.m``:

    Second-order observer for the desired Line-Of-Sight (LOS) angle and rate.
    The command can be computed using LOSchi.m, LOSpsi.m, ILOSpsi.m,
    ALOSpsi.m, or ALOS3D.m. Steps caused by waypoint switching are filtered by

      LOSangle_dot = LOSrate
      LOSrate_dot  = w_n^2 * ssa(LOScommand - LOSangle) - 2*w_n*LOSrate

    where w_n = K_f + sqrt(K_f), retaining the previous natural frequency.
    For a constant command on the selected angle branch, the transfer function

      LOSangle/LOScommand = w_n^2 / (s^2 + 2*w_n*s + w_n^2)

    is critically damped. Forward Euler integration advances the angle using
    the input rate. If the caller limits LOSrate between calls, this also
    limits the angle increment. Choose h*w_n < 1 for nonoscillatory response.
    The angle is left unwrapped; ssa selects the shortest command error.

    Inputs:
      LOSangle:    Estimate of the desired LOS angle at time k
      LOSrate:     Estimate of the desired LOS angular rate at time k
      LOScommand:  Commanded LOS angle at time k, computed using ALOSpsi.m,
                   ILOSpsi.m, LOSchi.m, etc.
      h:           Sampling time (s)
      K_f:         Positive tuning gain (typically 0.1-0.5)

    Outputs:
      LOSangle:    Updated estimate of the desired LOS angle at time k+1
      LOSrate:     Updated estimate of the desired LOS rate at time k+1

    Calls: ssa.m

    Original author: Thor I. Fossen
    Date:      2024-04-01
    Revisions:
      2024-08-15 : Added pole-placement algorithm for T_f.
      2026-06-27 : Corrected differentiator update to use LOSangle[k].
      2026-11-03 : Use consistent second-order angle and rate states, removing
                   direct angle-error injection from the angle update.
    """
    if K_f <= 0:
        raise ValueError("K_f must be positive")
    w_n = K_f + np.sqrt(K_f)
    rate_dot = w_n**2 * ssa(LOScommand - LOSangle) - 2 * w_n * LOSrate
    return float(LOSangle + h * LOSrate), float(LOSrate + h * rate_dot)
