"""Unmanned aerial vehicles ported from MSS ``CRAFT/UAV``."""

from collections.abc import Mapping

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..gnc.utils import satlim
from ..library.kinematics import Rquat, Rzyx, Tquat

Array = NDArray[np.float64]


def _flight_parameters() -> dict:
    return {
        "mass": 3.364,
        "inertia": np.array([[0.325, 0, -0.029], [0, 0.140, 0], [-0.029, 0, 0.400]]),
        "S": 0.75,
        "b": 2.10,
        "c": 0.36,
        "rho": 1.225,
        "g": 9.81,
        "C_T": np.array([0.0847, -0.2370, -0.0300, 0.1400]),
        "C_Q": np.array([-0.0211, 0.0112, 0.0082]),
        "D_prop": 0.3556,
        "I_prop": 3.46e-4,
        "K_E": 0.0157,
        "motorResistance": 0.017,
        "voltage": 16.0,
        "J_max": 0.831,
        "C_L": np.array([-0.077, 2.573, 17.119, 1.369]),
        "C_D": np.array([0.058, 0.480, -0.217, -0.034, 0.225]),
        "C_m": np.array([0.027, -0.274, -1.608, -0.276]),
        "C_Y": np.array([0.011, -0.285, -0.270, 0.108, 0.097]),
        "C_l": np.array([0.007, -0.108, -0.313, 0.037, 0.102]),
        "C_n": np.array([-0.00063, 0.022, -0.009, -0.050, -0.007]),
    }


def skywalkerX8(
    x: ArrayLike | None = None,
    ui: ArrayLike | None = None,
    v_w_n: ArrayLike | None = None,
    P: Mapping | None = None,
) -> dict | tuple[Array, dict]:
    """Skywalker X8 fixed-wing UAV.

    ``x`` is [v_b, omega_b, p_n, q, Omega_p] (14 states), ``ui`` is
    [elevator, aileron, throttle] and ``v_w_n`` the NED wind velocity. Return
    ``(xdot, air)``. As upstream, ``skywalkerX8()`` returns the parameters.

    MATLAB documentation
    --------------------
    From ``CRAFT/UAV/models/skywalkerX8.m``:

    skywalkerX8 Nonlinear 6-DOF model of the Skywalker X8 flying wing.

      P = skywalkerX8() returns the flight-test model parameters.
      [xdot, air] = skywalkerX8(x, ui, v_w_n, P) evaluates the dynamics.

      x = [u v w p q r xn yn zn eta eps1 eps2 eps3 Omega_p]'
      The first six states are BODY velocities and angular rates. Attitude
      uses a scalar-first quaternion rotating BODY vectors into NED. The
      position [xn yn zn]' is in NED (m), and Omega_p is the propeller speed
      (rad/s).

      ui = [delta_e delta_a delta_t]' contains the effective elevator and
      aileron angles (rad) and the applied throttle fraction [0,1]. For
      right and left elevon angles, delta_e = (right + left)/2 and
      delta_a = (left - right)/2. Servos and command delays can be modeled
      upstream of these inputs.

      v_w_n is the wind velocity in NED (m/s, default zero).
      P is optional. The air output gives NED ground velocity, airspeed,
      angle of attack, sideslip, and propeller thrust and torque.

      The model is intended for flight near the identified envelope.

    References
      Løw-Hansen, B., Hann, R., Gryte, K., Johansen, T. A. and Deiler, C. (2025).
        Modeling and identification of a small fixed-wing UAV using
        estimated aerodynamic angles. CEAS Aeronautical Journal, 16, 501-523.
        https://doi.org/10.1007/s13272-025-00816-3
        The model uses the airframe, propulsion, and aerodynamic data in
        Tables 1 and 6-8, available under https://creativecommons.org/licenses/by/4.0/.

      Gryte, K., Hann, R., Alam, M., Roháč, J., Johansen, T. A. and
        Fossen, T. I. (2018). Aerodynamic modeling of the Skywalker X8
        fixed-wing unmanned aerial vehicle. 2018 International Conference on
        Unmanned Aircraft Systems (ICUAS), Dallas, TX, USA, pp. 826-835.
        https://doi.org/10.1109/ICUAS.2018.8453370

    See also SIMskywalkerX8.
    """
    if x is None:
        return _flight_parameters()
    P = _flight_parameters() if P is None else P
    x = np.asarray(x, dtype=float).ravel()
    ui = np.asarray(ui, dtype=float).ravel()
    v_w_n = np.zeros(3) if v_w_n is None else np.asarray(v_w_n, dtype=float).ravel()

    nu1, nu2 = x[0:3], x[3:6]
    q_att = x[9:13]
    R = Rquat(q_att / np.linalg.norm(q_att))
    v_n = R @ nu1
    v_a_b = nu1 - R.T @ v_w_n
    V_a = np.linalg.norm(v_a_b)
    alpha = np.arctan2(v_a_b[2], v_a_b[0])
    beta = np.arctan2(v_a_b[1], np.hypot(v_a_b[0], v_a_b[2]))

    # Propeller and motor
    Omega_p = max(0, x[13])
    n_p = Omega_p / (2 * np.pi)
    J = min(P["J_max"], V_a / max(P["D_prop"] * n_p, np.finfo(float).eps))
    C_T = max(0, np.polyval(P["C_T"], J))
    C_Q = np.polyval(P["C_Q"], J)
    T = P["rho"] * P["D_prop"] ** 4 * n_p**2 * C_T
    Q = P["rho"] * P["D_prop"] ** 5 * n_p**2 * C_Q
    delta_t = satlim(ui[2], 0, 1)
    V_motor = P["voltage"] * delta_t
    Q_m = P["K_E"] * (V_motor - P["K_E"] * x[13]) / P["motorResistance"]
    Omega_p_dot = (Q_m - Q) / P["I_prop"]
    M_p = -np.array(
        [
            Q + P["I_prop"] * Omega_p_dot,
            P["I_prop"] * Omega_p * nu2[2],
            -P["I_prop"] * Omega_p * nu2[1],
        ]
    )

    # Aerodynamics
    delta_e, delta_a = ui[0], ui[1]
    b, c = P["b"], P["c"]
    nu2_star = np.array([b, c, b]) * nu2 / (2 * max(V_a, 0.1))
    reg_lon = np.array([1, alpha, nu2_star[1], delta_e])
    reg_lat = np.array([1, beta, nu2_star[0], nu2_star[2], delta_a])
    C_L = P["C_L"] @ reg_lon
    C_D = P["C_D"] @ np.array([1, nu2_star[1], C_T, C_L, C_L**2])
    qS = 0.5 * P["rho"] * V_a**2 * P["S"]
    F_a = qS * Rzyx(0, -alpha, 0) @ np.array([-C_D, P["C_Y"] @ reg_lat, -C_L])
    M_a = qS * np.array(
        [b * (P["C_l"] @ reg_lat), c * (P["C_m"] @ reg_lon), b * (P["C_n"] @ reg_lat)]
    )
    F = F_a + np.array([T, 0, 0]) + P["mass"] * P["g"] * R[2]
    M = M_a + M_p

    inertia = P["inertia"]
    xdot = np.concatenate(
        (
            F / P["mass"] - np.cross(nu2, nu1),
            np.linalg.solve(inertia, M - np.cross(nu2, inertia @ nu2)),
            v_n,
            Tquat(q_att) @ nu2,
            [Omega_p_dot],
        )
    )
    air = {
        "velocityNED": v_n,
        "airspeed": V_a,
        "alpha": alpha,
        "beta": beta,
        "thrust": T,
        "propellerTorque": Q,
    }
    return xdot, air
