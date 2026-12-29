"""Unmanned surface vehicles ported from MSS ``CRAFT/USV``."""

from collections.abc import Mapping

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..gnc.utils import sat, satlim
from ..hydro.maneuvering import computeManeuveringModel
from ..hydro.vessels import loadVessel
from ..library.constants import mssConstants
from ..library.currents import oceanCurrents
from ..library.kinematics import Hmtrx, Rzyx, Smtrx, eulerang
from ..library.modeling import addedMassSurge, crossFlowDrag, m2c

Array = NDArray[np.float64]


# Otter geometry, mass and propellers, shared by both models
_L, _B, _m = 2.0, 1.08, 55.0
_B_pont, _y_pont, _Cb_pont = 0.25, 0.395, 0.4
_k_pos, _k_neg = 0.02216 / 2, 0.01289 / 2  # per propeller
_Umax = 6 * 0.5144


def _n_limits() -> tuple[float, float]:
    """Propeller speed limits ``(n_min, n_max)`` in rad/s."""
    g = mssConstants().g
    return -np.sqrt(0.5 * 13.6 * g / _k_neg), np.sqrt(0.5 * 24.4 * g / _k_pos)


def _arguments(
    x: ArrayLike | None, n: ArrayLike | None, r_bP: ArrayLike
) -> tuple[Array, Array, Array]:
    x = np.zeros(12) if x is None else np.asarray(x, dtype=float).ravel()
    n = np.zeros(2) if n is None else np.asarray(n, dtype=float).ravel()
    if x.size != 12:
        raise ValueError("x vector must have dimension 12")
    if n.size != 2:
        raise ValueError("n vector must have dimension 2")
    return x, n, np.asarray(r_bP, dtype=float).ravel()


def _rigid_body(
    mP: float, r_bP: Array, nu2: Array
) -> tuple[Array, Array, Array, Array]:
    """``(MRB, CRB, Ig, r_bG)`` of hull and payload."""
    Ig_CG = _m * np.diag([(0.4 * _B) ** 2, (0.25 * _L) ** 2, (0.25 * _L) ** 2])
    r_hull_bG = np.array([0.2, 0, -0.2])
    r_bG = (_m * r_hull_bG + mP * r_bP) / (_m + mP)
    S_hull = Smtrx(r_hull_bG - r_bG)
    S_payload = Smtrx(r_bP - r_bG)
    Ig = Ig_CG - _m * S_hull @ S_hull - mP * S_payload @ S_payload

    zero = np.zeros((3, 3))
    MRB_CG = np.block([[(_m + mP) * np.eye(3), zero], [zero, Ig]])
    CRB_CG = np.block([[(_m + mP) * Smtrx(nu2), zero], [zero, -Smtrx(Ig @ nu2)]])
    H = Hmtrx(r_bG)
    return H.T @ MRB_CG @ H, H.T @ CRB_CG @ H, Ig, r_bG


def _thrust(n: Array) -> Array:
    """Generalized force of the two propellers, with saturated speeds."""
    n = satlim(n, *_n_limits())
    T = np.where(n > 0, _k_pos, _k_neg) * n * np.abs(n)
    return np.array([T[0] + T[1], 0, 0, 0, 0, _y_pont * T[0] - _y_pont * T[1]])


def _B_prop() -> Array:
    return _k_pos * np.array([[1, 1], [_y_pont, -_y_pont]])


def _crossflow(T: float, nu_r: Array) -> Array:
    """Strip theory drag of the two pontoons at draft ``T``."""
    tau = np.zeros(6)
    for y in (-_y_pont, _y_pont):
        H = Hmtrx([0, y, 0])
        tau += H.T @ crossFlowDrag(_L, _B_pont, T, H @ nu_r)
    return tau


def _payload_trim(G: Array, eta: Array, mP: float, r_bP: Array) -> Array:
    """Equilibrium ``eta_0`` in heave, roll and pitch under the payload."""
    f_payload = Rzyx(*eta[3:6]).T @ np.array([0, 0, mP * mssConstants().g])
    g_0 = np.concatenate((f_payload, Smtrx(r_bP) @ f_payload))
    eta_0 = np.zeros(6)
    eta_0[2:5] = np.linalg.solve(G[2:5, 2:5], g_0[2:5])
    return eta_0


def otter_legacy(
    x: ArrayLike | None = None,
    n: ArrayLike | None = None,
    mP: float = 25.0,
    r_bP: ArrayLike = (0.0, 0.0, 0.0),
    V_c: float = 0.0,
    beta_c: float = 0.0,
) -> tuple[Array, float, Array, Array | None, float, float]:
    """Otter USV without the RAO data of ``otter``.

    ``x`` has 12 states, ``n`` the two propeller speeds (rad/s), and the payload
    of mass ``mP`` is at ``r_bP``. Return
    ``(xdot, U, M, B_prop, n_min, n_max)``; ``B_prop`` is only given when the
    function is called without ``x``, as upstream.
    """
    at_rest = x is None
    x, n, r_bP = _arguments(x, n, r_bP)

    constant = mssConstants()
    g, rho = constant.g, constant.rho_water
    T_surge, T_sway, T_yaw = 5, 0.5, 1
    Cw_pont = 0.75

    nu, eta = x[:6], x[6:]
    U = np.linalg.norm(nu[:3])
    nu_c = np.array(
        [V_c * np.cos(beta_c - eta[5]), V_c * np.sin(beta_c - eta[5]), 0, 0, 0, 0]
    )
    nu_r = nu - nu_c
    nu_c_dot = np.concatenate((-Smtrx(nu[3:6]) @ nu_c[:3], np.zeros(3)))

    nabla = (_m + mP) / rho
    T = nabla / (2 * _Cb_pont * _B_pont * _L)
    MRB, CRB, Ig, r_bG = _rigid_body(mP, r_bP, nu[3:6])

    MA = -np.diag(
        [
            -addedMassSurge(_m + mP, _L, rho)[0],
            -1.5 * _m,
            -1.0 * _m,
            -0.2 * Ig[0, 0],
            -0.8 * Ig[1, 1],
            -1.7 * Ig[2, 2],
        ]
    )
    M = MRB + MA
    C = CRB + m2c(MA, nu_r)

    # Hydrostatics
    Aw_pont = Cw_pont * _L * _B_pont
    I_T = (
        2
        * (1 / 12)
        * _L
        * _B_pont**3
        * (6 * Cw_pont**3 / ((1 + Cw_pont) * (1 + 2 * Cw_pont)))
        + 2 * Aw_pont * _y_pont**2
    )
    I_L = 0.8 * 2 * (1 / 12) * _B_pont * _L**3
    KB = (1 / 3) * (5 * T / 2 - 0.5 * nabla / Aw_pont)
    KG = T - r_bG[2]
    GM_T = KB + I_T / nabla - KG
    GM_L = KB + I_L / nabla - KG
    G33 = rho * g * (2 * Aw_pont)
    G44 = rho * g * nabla * GM_T
    G55 = rho * g * nabla * GM_L
    H = Hmtrx([-0.2, 0, 0])  # centre of flotation
    G = H.T @ np.diag([0, 0, G33, G44, G55, 0]) @ H

    # Linear damping, from the stiffness at the centre of flotation
    w3 = np.sqrt(G33 / M[2, 2])
    w4 = np.sqrt(G44 / M[3, 3])
    w5 = np.sqrt(G55 / M[4, 4])
    Xu = -M[0, 0] / T_surge
    Xuu = -24.4 * g / _Umax**2
    Yv = -M[1, 1] / T_sway
    Zw = -2 * 0.3 * w3 * M[2, 2]
    Kp = -2 * 0.2 * w4 * M[3, 3]
    Mq = -2 * 0.4 * w5 * M[4, 4]
    Nr = -M[5, 5] / T_yaw

    tau_damp = np.array(
        [
            Xu * np.exp(-3 * abs(nu_r[0])) * nu_r[0] + Xuu * abs(nu_r[0]) * nu_r[0],
            Yv * nu_r[1],
            Zw * nu_r[2],
            Kp * nu_r[3],
            Mq * nu_r[4],
            Nr * (1 + 10 * abs(nu_r[5])) * nu_r[5],
        ]
    )

    eta_0 = _payload_trim(G, eta, mP, r_bP)
    J = eulerang(*eta[3:6])[0]
    total = _thrust(n) + tau_damp + _crossflow(T, nu_r) - C @ nu_r - G @ (eta - eta_0)
    xdot = np.concatenate((nu_c_dot + np.linalg.solve(M, total), J @ nu))
    n_min, n_max = _n_limits()
    return xdot, U, M, _B_prop() if at_rest else None, n_min, n_max


class otter:
    """Otter USV with hydrodynamic data computed by Capytaine."""

    def __init__(self) -> None:
        self.matrices = None
        self._current = oceanCurrents()

    def __call__(
        self,
        x: ArrayLike | None = None,
        n: ArrayLike | None = None,
        mP: float = 25.0,
        r_bP: ArrayLike = (0.0, 0.0, 0.0),
        V_c: float = 0.0,
        beta_c: float = 0.0,
    ) -> tuple[Array, float, Array, Array | None, float, float]:
        """Return ``(xdot, U, M, B_prop, n_min, n_max)``.

        The arguments are those of ``otter_legacy``. ``B_prop`` is only given
        when called without ``x``, as upstream.
        """
        at_rest = x is None
        x, n, r_bP = _arguments(x, n, r_bP)
        if self.matrices is None:
            self.matrices = self._hydrodynamics()
        MA, D, G = self.matrices

        rho = mssConstants().rho_water
        nu, eta = x[:6], x[6:]
        U = np.linalg.norm(nu[:3])
        nu_c, nu_c_dot = self._current(V_c, beta_c, 0, eta[3:6], nu[3:6])
        nu_r = nu - nu_c

        T = (_m + mP) / rho / (2 * _Cb_pont * _B_pont * _L)  # draft
        MRB, CRB, _, _ = _rigid_body(mP, r_bP, nu[3:6])
        CA = m2c(MA, nu_r)
        for i, j in ((4, 2), (4, 0), (5, 0), (5, 1)):
            CA[i, j] = CA[j, i] = 0
        M = MRB + MA

        Xuu = -24.4 * mssConstants().g / _Umax**2
        D_nl = D.copy()
        D_nl[0, 0] = D[0, 0] * np.exp(-3 * abs(nu_r[0])) - Xuu * abs(nu_r[0])
        for i, kappa in ((3, 5), (4, 0), (5, 5)):
            D_nl[i, i] = D[i, i] * (1 + kappa * abs(nu_r[i]))

        eta_0 = _payload_trim(G, eta, mP, r_bP)
        total = (
            _thrust(n)
            + _crossflow(T, nu_r)
            - D_nl @ nu_r
            - (CRB + CA) @ nu_r
            - G @ (eta - eta_0)
        )
        J = eulerang(*eta[3:6])[0]
        xdot = np.concatenate((nu_c_dot + np.linalg.solve(M, total), J @ nu))
        n_min, n_max = _n_limits()
        return xdot, U, M, _B_prop() if at_rest else None, n_min, n_max

    @staticmethod
    def _hydrodynamics() -> tuple[Array, Array, Array]:
        """Added mass, damping and stiffness about the body origin."""
        vessel = loadVessel("otter_80kg.mat")
        vessel["powerBased"]["T_126"] = [5, 0.5, 1]
        vessel["powerBased"]["delta_zeta_345"] = [0, 0.2, 0.1]
        vessel = computeManeuveringModel(vessel, 3.0)
        H = Hmtrx(np.ravel(vessel["main"]["CG"]))
        powerBased = vessel["powerBased"]
        return (
            H.T @ powerBased["A_eq"] @ H,
            H.T @ (powerBased["Bv"] + powerBased["B_eq"]) @ H,
            H.T @ vessel["C"][:, :, 0] @ H,
        )


def surveyUSV(
    x: ArrayLike, tau_ext: ArrayLike, vessel: Mapping, gyro: Mapping
) -> tuple[Array, float, float]:
    """Survey USV with an optional roll gyrostabilizer.

    ``x = [nu, eta, alpha, v_gimbal]``; ``vessel`` and ``gyro`` are dictionaries
    with the field names of the MATLAB structures. Return
    ``(xdot, tau_cmd, tau_p)``.
    """
    x = np.asarray(x, dtype=float).ravel()
    tau_ext = np.array(tau_ext, dtype=float).ravel()
    nu, eta = x[:6], x[6:12]
    alpha, v_gimbal = x[12], x[13]
    c = np.cos(alpha)
    p = nu[3]

    D = np.asarray(vessel["D"], dtype=float)
    d_quad = np.diag(D)[3:6] * np.ravel(vessel["powerBased"]["nonlinear_456"])
    damping = D @ nu
    damping[3:6] += d_quad * np.abs(nu[3:6]) * nu[3:6]
    if gyro["enabled"]:
        tau_ext[3] -= gyro["K_g"] * v_gimbal * c

    C = m2c(vessel["M"], nu)
    G = np.asarray(vessel["G"], dtype=float)
    Minv = np.asarray(vessel["Minv"], dtype=float)
    nu_dot = Minv @ (tau_ext - C @ nu - damping - G @ eta)
    eta_dot = eulerang(*eta[3:6])[0] @ nu

    tau_cmd = tau_p = 0.0
    gimbal_dot = np.zeros(2)
    if gyro["enabled"]:
        ratio = gyro["k"] / gyro["K_g"]
        sigma = ratio * c * p
        sigma_dot = ratio * (c * nu_dot[3] - p * v_gimbal * np.sin(alpha))
        v_d = sigma - gyro["lambda"] * alpha
        e_v = v_gimbal - v_d
        d = gyro["B_g"] + gyro["D_g"] * abs(v_gimbal)
        gravity = gyro["G_g"] * np.sin(alpha)
        tau_cmd = (
            gyro["I_g"] * (sigma_dot - gyro["lambda"] * v_gimbal)
            + d * v_d
            + gravity
            - gyro["K_v"] * e_v
        )
        tau_p = sat(tau_cmd, gyro["tau_max"])
        T = gyro["K_g"] * c * p + tau_p - gravity
        if abs(v_gimbal) < gyro["delta"]:  # stick
            friction = np.sign(T) * min(abs(T), gyro["K_coulomb"])
        else:
            friction = gyro["K_coulomb"] * np.sign(v_gimbal) + d * v_gimbal
        gimbal_dot = np.array([v_gimbal, (T - friction) / gyro["I_g"]])
    return np.concatenate((nu_dot, eta_dot, gimbal_dot)), tau_cmd, tau_p
