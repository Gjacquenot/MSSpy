"""Surface ships ported from MSS ``CRAFT/SHIP``.

The speed of these models is in m/s, angles in radians and shaft speeds in rpm.
"""

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..gnc.utils import sat
from ..hydro.maneuvering import computeManeuveringModel
from ..hydro.vessels import loadVessel
from ..library.constants import mssConstants
from ..library.currents import oceanCurrents
from ..library.kinematics import Hmtrx, Smtrx, eulerang
from ..library.modeling import XuuITTC, addedMassSurge, crossFlowDrag, m2c, thrConfig

Array = NDArray[np.float64]


def _states(x: ArrayLike, n: int, name: str = "x") -> Array:
    x = np.asarray(x, dtype=float).ravel()
    if x.size != n:
        raise ValueError(f"{name}-vector must have dimension {n}")
    return x


def _rudder(delta_c: float, delta: float, delta_max: float, rate_max: float) -> float:
    """Saturated rudder rate; the limits are in degrees."""
    delta_c = sat(delta_c, np.deg2rad(delta_max))
    return sat(delta_c - delta, np.deg2rad(rate_max))


def mariner(x: ArrayLike, ui: ArrayLike, U0: float = 7.7175) -> tuple[Array, float]:
    """Mariner class vessel, x = [u, v, r, x, y, psi, delta]. Return ``(xdot, U)``."""
    x = _states(x, 7)
    ui = _states(ui, 1, "u")[0]
    L = 160.93
    U = np.sqrt((U0 + x[0]) ** 2 + x[1] ** 2)

    u, v, r = x[0] / U, x[1] / U, x[2] * L / U
    psi, delta = x[5], x[6]
    delta_dot = _rudder(-ui, delta, 40, 5)

    m, Iz, xG = 798e-5, 39.2e-5, -0.023

    Xudot, Yvdot, Nvdot = -42e-5, -748e-5, 4.646e-5
    Xu, Yrdot, Nrdot = -184e-5, -9.354e-5, -43.8e-5
    Xuu, Yv, Nv = -110e-5, -1160e-5, -264e-5
    Xuuu, Yr, Nr = -215e-5, -499e-5, -166e-5
    Xvv, Yvvv, Nvvv = -899e-5, -8078e-5, 1636e-5
    Xrr, Yvvr, Nvvr = 18e-5, 15356e-5, -5483e-5
    Xdd, Yvu, Nvu = -95e-5, -1160e-5, -264e-5
    Xudd, Yru, Nru = -190e-5, -499e-5, -166e-5
    Xrv, Yd, Nd = 798e-5, 278e-5, -139e-5
    Xvd, Yddd, Nddd = 93e-5, -90e-5, 45e-5
    Xuvd, Yud, Nud = 93e-5, 556e-5, -278e-5
    Yuud, Nuud = 278e-5, -139e-5
    Yvdd, Nvdd = -4e-5, 13e-5
    Yvvd, Nvvd = 1190e-5, -489e-5
    Y0, N0 = -4e-5, 3e-5
    Y0u, N0u = -8e-5, 6e-5
    Y0uu, N0uu = -4e-5, 3e-5

    m11 = m - Xudot
    m22 = m - Yvdot
    m23 = m * xG - Yrdot
    m32 = m * xG - Nvdot
    m33 = Iz - Nrdot

    X = (
        Xu * u
        + Xuu * u**2
        + Xuuu * u**3
        + Xvv * v**2
        + Xrr * r**2
        + Xrv * r * v
        + Xdd * delta**2
        + Xudd * u * delta**2
        + Xvd * v * delta
        + Xuvd * u * v * delta
    )
    Y = (
        Yv * v
        + Yr * r
        + Yvvv * v**3
        + Yvvr * v**2 * r
        + Yvu * v * u
        + Yru * r * u
        + Yd * delta
        + Yddd * delta**3
        + Yud * u * delta
        + Yuud * u**2 * delta
        + Yvdd * v * delta**2
        + Yvvd * v**2 * delta
        + (Y0 + Y0u * u + Y0uu * u**2)
    )
    N = (
        Nv * v
        + Nr * r
        + Nvvv * v**3
        + Nvvr * v**2 * r
        + Nvu * v * u
        + Nru * r * u
        + Nd * delta
        + Nddd * delta**3
        + Nud * u * delta
        + Nuud * u**2 * delta
        + Nvdd * v * delta**2
        + Nvvd * v**2 * delta
        + (N0 + N0u * u + N0uu * u**2)
    )

    detM22 = m22 * m33 - m23 * m32
    xdot = np.array(
        [
            X * (U**2 / L) / m11,
            -(-m33 * Y + m23 * N) * (U**2 / L) / detM22,
            (-m32 * Y + m22 * N) * (U**2 / L**2) / detM22,
            (np.cos(psi) * (U0 / U + u) - np.sin(psi) * v) * U,
            (np.sin(psi) * (U0 / U + u) + np.cos(psi) * v) * U,
            r * (U / L),
            delta_dot,
        ]
    )
    return xdot, U


def container(x: ArrayLike, ui: ArrayLike) -> tuple[Array, float]:
    """Container ship, x = [u, v, r, x, y, psi, p, phi, delta, n].

    ``ui = [delta_c, n_c]`` with n_c in rpm. Return ``(xdot, U)``.
    """
    return _container(_states(x, 10), ui)


def _container(
    x: Array,
    ui: ArrayLike,
    delta_max: float = 10,
    rate_max: float = 5,
    roll_damping_variant: bool = False,
    K_ext: float = 0.0,
) -> tuple[Array, float]:
    """The container model, with the changes of the copy in ``exRRD2``.

    That copy has other rudder limits (deg), uses cos(v) for the surge speed in
    the propeller inflow and adds the roll moment ``K_ext``.
    """
    ui = _states(ui, 2, "u")
    L = 175.0
    U = np.sqrt(x[0] ** 2 + x[1] ** 2)
    if U <= 0:
        raise ValueError("The ship must have speed greater than zero")
    if x[9] <= 0:
        raise ValueError("The propeller RPM must be greater than zero")

    delta_c = ui[0]
    u, v = x[0] / U, x[1] / U
    p, r = x[6] * L / U, x[2] * L / U
    phi, psi, delta = x[7], x[5], x[8]
    delta_dot = _rudder(delta_c, delta, delta_max, rate_max)

    m, mx, my = 0.00792, 0.000238, 0.007049
    Ix, alphay, lx, ly = 0.0000176, 0.05, 0.0313, 0.0313
    Iz = 0.000456
    Jx, Jz = 0.0000034, 0.000419

    constant = mssConstants()
    g, rho = constant.g, constant.rho_water
    nabla = 21222.0
    AR = 33.0376
    Delta, D, GM = 1.8219, 6.533, 0.3 / L
    t = 0.175
    W = rho * g * nabla / (rho * L**2 * U**2 / 2)

    Xuu, Xvr, Xrr = -0.0004226, -0.00311, 0.00020
    Xphiphi, Xvv = -0.00020, -0.00386
    Kv, Kr, Kp = 0.0003026, -0.000063, -0.0000075
    Kphi, Kvvv, Krrr = -0.000021, 0.002843, -0.0000462
    Kvvr, Kvrr, Kvvphi = -0.000588, 0.0010565, -0.0012012
    Kvphiphi, Krrphi, Krphiphi = -0.0000793, -0.000243, 0.00003569
    Yv, Yr, Yp = -0.0116, 0.00242, 0.0
    Yphi, Yvvv, Yrrr = -0.000063, -0.109, 0.00177
    Yvvr, Yvrr, Yvvphi = 0.0214, -0.0405, 0.04605
    Yvphiphi, Yrrphi, Yrphiphi = 0.00304, 0.009325, -0.001368
    Nv, Nr, Np = -0.0038545, -0.00222, 0.000213
    Nphi, Nvvv, Nrrr = -0.0001424, 0.001492, -0.00229
    Nvvr, Nvrr, Nvvphi = -0.0424, 0.00156, -0.019058
    Nvphiphi, Nrrphi, Nrphiphi = -0.0053766, -0.0038592, 0.0024195

    kk, epsilon, xR = 0.631, 0.921, -0.5
    wp, tau, xp = 0.184, 1.09, -0.526
    cpv, cpr, ga = 0.0, 0.0, 0.088
    cRr, cRrrr, cRrrv = -0.156, -0.275, 1.96
    cRX, aH, zR = 0.71, 0.237, 0.033
    xH = -0.48

    m11 = m + mx
    m22 = m + my
    m32 = -my * ly
    m42 = my * alphay
    m33 = Ix + Jx
    m44 = Iz + Jz

    # Shaft speed in rps
    n_max = 160
    n_c = sat(ui[1] / 60, n_max / 60)
    n = x[9] / 60
    Tm = 5.65 / n if n > 0.3 else 18.83
    n_dot = 1 / Tm * (n_c - n) * 60

    # Hydrodynamic forces and moments
    vR = ga * v + cRr * r + cRrrr * r**3 + cRrrv * r**2 * v
    uP = (np.cos(v) if roll_damping_variant else u) * (
        (1 - wp) + tau * ((v + xp * r) ** 2 + cpv * v + cpr * r)
    )
    J = uP * U / (n * D)
    KT = 0.527 - 0.455 * J
    uR = uP * epsilon * np.sqrt(1 + 8 * kk * KT / (np.pi * J**2))
    alphaR = delta + np.arctan(vR / uR)
    FN = (
        -((6.13 * Delta) / (Delta + 2.25))
        * (AR / L**2)
        * (uR**2 + vR**2)
        * np.sin(alphaR)
    )
    T = 2 * rho * D**4 / (U**2 * L**2 * rho) * KT * n * abs(n)

    X = (
        Xuu * u**2
        + (1 - t) * T
        + Xvr * v * r
        + Xvv * v**2
        + Xrr * r**2
        + Xphiphi * phi**2
        + cRX * FN * np.sin(delta)
        + (m + my) * v * r
    )
    Y = (
        Yv * v
        + Yr * r
        + Yp * p
        + Yphi * phi
        + Yvvv * v**3
        + Yrrr * r**3
        + Yvvr * v**2 * r
        + Yvrr * v * r**2
        + Yvvphi * v**2 * phi
        + Yvphiphi * v * phi**2
        + Yrrphi * r**2 * phi
        + Yrphiphi * r * phi**2
        + (1 + aH) * FN * np.cos(delta)
        - (m + mx) * u * r
    )
    K = (
        Kv * v
        + Kr * r
        + Kp * p
        + Kphi * phi
        + Kvvv * v**3
        + Krrr * r**3
        + Kvvr * v**2 * r
        + Kvrr * v * r**2
        + Kvvphi * v**2 * phi
        + Kvphiphi * v * phi**2
        + Krrphi * r**2 * phi
        + Krphiphi * r * phi**2
        - (1 + aH) * zR * FN * np.cos(delta)
        + mx * lx * u * r
        - W * GM * phi
    )
    N = (
        Nv * v
        + Nr * r
        + Np * p
        + Nphi * phi
        + Nvvv * v**3
        + Nrrr * r**3
        + Nvvr * v**2 * r
        + Nvrr * v * r**2
        + Nvvphi * v**2 * phi
        + Nvphiphi * v * phi**2
        + Nrrphi * r**2 * phi
        + Nrphiphi * r * phi**2
        + (xR + aH * xH) * FN * np.cos(delta)
    )

    K = K + K_ext
    detM = m22 * m33 * m44 - m32**2 * m44 - m42**2 * m33
    xdot = np.array(
        [
            X * (U**2 / L) / m11,
            -((-m33 * m44 * Y + m32 * m44 * K + m42 * m33 * N) / detM) * (U**2 / L),
            ((-m42 * m33 * Y + m32 * m42 * K + N * m22 * m33 - N * m32**2) / detM)
            * (U**2 / L**2),
            (np.cos(psi) * u - np.sin(psi) * np.cos(phi) * v) * U,
            (np.sin(psi) * u + np.cos(psi) * np.cos(phi) * v) * U,
            np.cos(phi) * r * (U / L),
            ((-m32 * m44 * Y + K * m22 * m44 - K * m42**2 + m32 * m42 * N) / detM)
            * (U**2 / L**2),
            p * (U / L),
            delta_dot,
            n_dot,
        ]
    )
    return xdot, U


def Lcontainer(x: ArrayLike, ui: ArrayLike, U0: float = 7.0) -> tuple[Array, float]:
    """Linearized container ship at speed ``U0``, ``ui = delta_c``.

    x = [u, v, r, x, y, psi, p, phi, delta]. Return ``(xdot, U)``.
    """
    x = _states(x, 9)
    delta_c = np.ravel(ui)[0]
    if U0 <= 0:
        raise ValueError("The ship must have speed greater than zero")
    L = 175.0
    U = np.sqrt(U0**2 + x[1] ** 2)

    v, r, psi, p, phi, delta = x[1], x[2], x[5], x[6], x[7], x[8]
    nu = np.array([v, r, p])
    eta = np.array([x[4], psi, phi])

    T = np.diag([1, 1 / L, 1 / L])
    Tinv = np.diag([1, L, L])
    M = np.array(
        [
            [0.01497, 0.0003525, -0.0002205],
            [0.0003525, 0.000875, 0],
            [-0.0002205, 0, 0.0000210],
        ]
    )
    N = np.array(
        [
            [0.012035, 0.00522, 0],
            [0.0038436, 0.00243, -0.000213],
            [-0.000314, 0.0000692, 0.0000075],
        ]
    )
    G = np.array([[0, 0, 0.0000704], [0, 0, 0.0001468], [0, 0, 0.0004966]])
    b = np.array([-0.002578, 0.00126, 0.0000855])
    delta_dot = _rudder(delta_c, delta, 10, 5)

    force = (
        (U**2 / L) * T @ b * delta
        - (U / L) * T @ N @ Tinv @ nu
        - (U / L) ** 2 * T @ G @ Tinv @ eta
    )
    nudot = np.linalg.solve(T @ M @ Tinv, force)
    xdot = np.array(
        [
            0,
            nudot[0],
            nudot[1],
            np.cos(psi) * U0 - np.sin(psi) * np.cos(phi) * v,
            np.sin(psi) * U0 + np.cos(psi) * np.cos(phi) * v,
            np.cos(phi) * r,
            nudot[2],
            p,
            delta_dot,
        ]
    )
    return xdot, U


def tanker(x: ArrayLike, ui: ArrayLike) -> tuple[Array, float]:
    """Tanker in shallow water, x = [u, v, r, x, y, psi, delta, n].

    ``ui = [delta_c, n_c, h]`` with n_c in rpm and water depth h >= 18.5 m.
    Return ``(xdot, U)``. A shaft speed that makes the rudder flow speed
    imaginary gives NaN (MATLAB returns complex numbers there).
    """
    return _tanker(x, ui)[:2]


def tankerSteering(x: ArrayLike, ui: ArrayLike) -> dict:
    """Steering gains of the tanker, for the design of a heading autopilot.

    ``x`` and ``ui`` are those of ``tanker``, at the design speed and shaft speed.
    Return ``M66``, the yaw inertia, ``K_delta``, the yaw moment per radian of
    ``-delta`` when steering straight ahead, and ``delta_max`` (rad). This is
    the third output of the MATLAB function.
    """
    return _tanker(x, ui)[2]


def _tanker(x: ArrayLike, ui: ArrayLike) -> tuple[Array, float, dict]:
    x = _states(x, 8)
    ui = _states(ui, 3, "u")
    L = 304.8
    u, v, r, psi, delta = x[0], x[1], x[2], x[5], x[6]
    n = x[7] / 60
    U = np.sqrt(u**2 + v**2)

    delta_c, n_c, h = ui[0], ui[1] / 60, ui[2]
    n_max = 80
    t, Tm, T = 0.22, 50.0, 18.46
    cun, cnn = 0.605, 38.2
    Tuu, Tun, Tnn = -0.00695, -0.00063, 0.0000354
    m11, m22, m33 = 1.050, 2.020, 0.1232
    d11, d22, d33 = 2.020, -0.752, -0.231

    YT, NT = 0.04, -0.02
    Xuu, Yvv, Nvr = -0.0377, -2.400, -0.300
    Xvv, Yuv, Nuv = 0.3, -1.205, -0.451
    Xudotz, Yvdotz, Nrdotz = -0.05, -0.387, -0.0045
    Xuuz, Yurz, Nurz = -0.0061, 0.182, -0.047
    Xvrz, Yvvz, Nvrz = 0.387, -1.5, -0.120
    Xccdd, Yuvz, Nuvz = -0.093, 0.0, -0.241
    Xccbd, Yccd, Nccd = 0.152, 0.208, -0.098
    Xvvzz, Yccbbd, Nccbbd = 0.0125, -2.16, 0.688
    Yccbbdz, Nccbbdz = -0.191, 0.344

    if h < 18.5:
        raise ValueError("The depth must be larger than the draft (18.5 m)")
    z = T / (h - T)
    if z >= 0.8:
        Yuvz = -0.85 * (1 - 0.8 / z)

    delta_dot = _rudder(delta_c, delta, 10, 2.33)
    n_c = sat(n_c, n_max / 60)
    n_dot = 1 / Tm * (n_c - n) * 60

    if u <= 0:
        raise ValueError("u must be larger than zero")

    beta = np.arctan(v / u)
    gT = 1 / L * Tuu * u**2 + Tun * u * n + L * Tnn * abs(n) * n
    c = np.sqrt(cun * u * n + cnn * n**2)
    cc = abs(c) * c
    bbd = cc * abs(beta) * beta * abs(delta)

    gX = (
        1
        / L
        * (
            Xuu * u**2
            + L * d11 * v * r
            + Xvv * v**2
            + Xccdd * cc * delta**2
            + Xccbd * cc * beta * delta
            + L * gT * (1 - t)
            + Xuuz * u**2 * z
            + L * Xvrz * v * r * z
            + Xvvzz * v**2 * z**2
        )
    )
    gY = (
        1
        / L
        * (
            Yuv * u * v
            + Yvv * abs(v) * v
            + Yccd * cc * delta
            + L * d22 * u * r
            + Yccbbd * bbd
            + YT * gT * L
            + L * Yurz * u * r * z
            + Yuvz * u * v * z
            + Yvvz * abs(v) * v * z
            + Yccbbdz * bbd * z
        )
    )
    gLN = (
        Nuv * u * v
        + L * Nvr * abs(v) * r
        + Nccd * cc * delta
        + L * d33 * u * r
        + Nccbbd * bbd
        + L * NT * gT
        + L * Nurz * u * r * z
        + Nuvz * u * v * z
        + L * Nvrz * abs(v) * r * z
        + Nccbbdz * bbd * z
    )

    m11 = m11 - Xudotz * z
    m22 = m22 - Yvdotz * z
    m33 = m33 - Nrdotz * z
    M66 = L**2 * m33
    steering = {
        "M66": M66,
        "K_delta": -Nccd * (cun * u * n + cnn * n**2),
        "delta_max": np.deg2rad(10),
    }
    xdot = np.array(
        [
            gX / m11,
            gY / m22,
            gLN / M66,
            np.cos(psi) * u - np.sin(psi) * v,
            np.sin(psi) * u + np.cos(psi) * v,
            r,
            delta_dot,
            n_dot,
        ]
    )
    return xdot, U, steering


def clarke83(
    U: float,
    L: float,
    B: float,
    T: float,
    Cb: float,
    R66: float,
    xg: float,
    T_surge: float | None = None,
) -> tuple[Array, Array]:
    """Linear (M, N) matrices in surge, sway and yaw by Clarke et al. (1983)."""
    rho = mssConstants().rho_water
    m = rho * Cb * L * B * T
    Iz = m * R66**2 + m * xg**2
    MRB = np.array([[m, 0, 0], [0, m, m * xg], [0, m * xg, Iz]])

    Xudot = -addedMassSurge(m, L)[0]
    if T_surge is None:
        T_surge = L
    U = U + 0.001
    Xu = -((m - Xudot) / T_surge) / (0.5 * rho * L**2 * U)
    Xudot = Xudot / (0.5 * rho * L**3)

    S = np.pi * (T / L) ** 2
    Yvdot = -S * (1 + 0.16 * Cb * B / T - 5.1 * (B / L) ** 2)
    Yrdot = -S * (0.67 * B / L - 0.0033 * (B / T) ** 2)
    Nvdot = -S * (1.1 * B / L - 0.041 * (B / T))
    Nrdot = -S * (1 / 12 + 0.017 * Cb * (B / T) - 0.33 * (B / L))
    Yv = -S * (1 + 0.4 * Cb * (B / T))
    Yr = -S * (-1 / 2 + 2.2 * (B / L) - 0.08 * (B / T))
    Nv = -S * (1 / 2 + 2.4 * (T / L))
    Nr = -S * (1 / 4 + 0.039 * (B / T) - 0.56 * (B / L))

    MA_prime = np.array([[-Xudot, 0, 0], [0, -Yvdot, -Yrdot], [0, -Nvdot, -Nrdot]])
    N_prime = np.array([[-Xu, 0, 0], [0, -Yv, -Yr], [0, -Nv, -Nr]])
    scale = np.diag([1, 1, 1 / L])
    inverse = np.diag([1, 1, L])
    MA = (0.5 * rho * L**3) * inverse @ inverse @ (scale @ MA_prime @ inverse)
    N = (0.5 * rho * L**2 * U) * inverse @ inverse @ (scale @ N_prime @ inverse)
    return MRB + MA, N


def _linear_interp(x: float, xp: list, fp: list) -> float:
    """Piecewise linear interpolation with linear extrapolation."""
    i = int(np.clip(np.searchsorted(xp, x) - 1, 0, len(xp) - 2))
    return fp[i] + (x - xp[i]) * (fp[i + 1] - fp[i]) / (xp[i + 1] - xp[i])


def frigate(
    r: float, U: float, delta: float, delta_c: float, d_r: float = 0.0
) -> tuple[float, float, float]:
    """Nonlinear Norrbin model of a frigate. Return ``(psi_dot, r_dot, delta_dot)``."""
    if not 5 <= U <= 12:
        raise ValueError("U should be between 5-12 m/s")
    speed = [6, 9, 12]
    K = _linear_interp(U, speed, [0.08, 0.18, 0.23])
    T = _linear_interp(U, speed, [20, 27, 21])
    n3 = _linear_interp(U, speed, [0.4, 0.6, 0.3])

    delta_c = sat(delta_c, np.deg2rad(30))
    delta_dot = sat(delta_c - delta, np.deg2rad(10))  # T_delta = 1 s
    r_dot = (1 / T) * (K * delta + d_r - n3 * r**3 - r)
    return r, r_dot, delta_dot


def zeefakkel(
    r: float, U: float, delta: float, delta_c: float, d_r: float = 0.0
) -> tuple[float, float, float]:
    """Norrbin model of ms Zeefakkel. Return ``(psi_dot, r_dot, delta_dot)``."""
    if not 1 <= U <= 7:
        raise ValueError("U should be between 1-7 m/s")
    speed = [2, 2.6, 3.6, 4, 5, 6.2]
    K = _linear_interp(U, speed, [0.15, 0.19, 0.29, 0.37, 0.50, 0.83])
    T = _linear_interp(U, speed, [33, 33, 33, 33, 31, 43])

    delta_c = sat(delta_c, np.deg2rad(30))
    delta_dot = sat(delta_c - delta, np.deg2rad(10))
    r_dot = (1 / T) * (K * delta + d_r - 0.4 * r**3 - r)
    return r, r_dot, delta_dot


def northernClipper(
    x: ArrayLike | None = None, tau: ArrayLike | None = None
) -> tuple[Array, float, Array, Array]:
    """Supply vessel model, x = [x, y, psi, u, v, r]. Return ``(xdot, U, M, D)``."""
    x = np.zeros(6) if x is None else _states(x, 6)
    tau = np.zeros(3) if tau is None else _states(tau, 3, "u")
    L = 76.2
    g = mssConstants().g
    mass = 6000e3
    T = np.diag([1, 1, 1 / L])
    Tinv = np.diag([1, 1, L])
    Mbis = np.array([[1.1274, 0, 0], [0, 1.8902, -0.0744], [0, -0.0744, 0.1278]])
    Dbis = np.array([[0.0358, 0, 0], [0, 0.1183, -0.0124], [0, -0.0041, 0.0308]])

    psi = x[2]
    R = np.array(
        [[np.cos(psi), -np.sin(psi), 0], [np.sin(psi), np.cos(psi), 0], [0, 0, 1]]
    )
    M = mass * Tinv @ Tinv @ (T @ Mbis @ Tinv)
    D = mass * Tinv @ Tinv @ (np.sqrt(g / L) * T @ Dbis @ Tinv)

    nu = x[3:6]
    xdot = np.concatenate((R @ nu, np.linalg.solve(M, tau - D @ nu)))
    return xdot, np.hypot(x[3], x[4]), M, D


def navalvessel(x: ArrayLike, tau: ArrayLike) -> tuple[Array, float]:
    """Multipurpose naval vessel, x = [u, v, p, r, phi, psi].

    ``tau = [X, Y, K, N]``. Return ``(xdot, U)``.
    """
    x = _states(x, 6)
    tau = _states(tau, 4, "tau")
    constant = mssConstants()
    g, rho = constant.g, constant.rho_water

    disp = 357.0
    m = disp * rho
    Izz, Ixx = 47.934e6, 2.3763e6
    gm = 1.1
    VCG, D = 3.36, 2.3
    xG = -3.38
    zG = -(VCG - D)

    Xudot, Xuau, Xvr = -17400.0, -1.96e3, 0.33 * m
    Yvdot, Ypdot, Yrdot = -393000.0, -296000.0, -1400000.0
    Yauv, Yur, Yvav, Yrar = -11800.0, 131000.0, -3700.0, 0.0
    Yvar, Yrav = -794000.0, -182000.0
    Ybauv, Ybaur, Ybuu = 10800.0, 251000.0, -74.0
    Kvdot, Kpdot, Krdot = 296000.0, -774000.0, 0.0
    Kauv, Kur, Kvav = 9260.0, -102000.0, 29300.0
    Kvar, Krav = 621000.0, 142000.0
    Kbauv, Kbaur, Kbuu = -8400.0, -196000.0, -1180.0
    Kaup, Kpap, Kp = -15500.0, -416000.0, -500000.0
    Kbbb = -0.325 * m * g
    Nvdot, Npdot, Nrdot = 538000.0, 0.0, -38.7e6
    Nauv, Naur = -92000.0, -4710000.0
    Nrar, Nrav = -202000000.0, -15600000.0
    Nbauv, Nbuar, Nbuau = -214000.0, -4980000.0, -8000.0

    u, v, p, r, b, _ = x
    U = np.sqrt(u**2 + v**2)
    Xe, Ye, Ke, Ne = tau
    au, av, ar, ap = abs(u), abs(v), abs(r), abs(p)

    M = np.array(
        [
            [m - Xudot, 0, 0, 0, 0, 0],
            [0, m - Yvdot, -(m * zG + Ypdot), m * xG - Yrdot, 0, 0],
            [0, -(m * zG + Kvdot), Ixx - Kpdot, -Krdot, 0, 0],
            [0, m * xG - Nvdot, -Npdot, Izz - Nrdot, 0, 0],
            [0, 0, 0, 0, 1, 0],
            [0, 0, 0, 0, 0, 1],
        ]
    )

    Xh = Xuau * u * au + Xvr * v * r
    Yh = (
        Yauv * au * v
        + Yur * u * r
        + Yvav * v * av
        + Yrar * r * ar
        + Yvar * v * ar
        + Yrav * r * av
        + Ybauv * b * abs(u * v)
        + Ybaur * b * abs(u * r)
        + Ybuu * b * u**2
    )
    Kh = (
        Kauv * au * v
        + Kur * u * r
        + Kvav * v * av
        + Kvar * v * ar
        + Krav * r * av
        + Kbauv * b * abs(u * v)
        + Kbaur * b * abs(u * r)
        + Kbuu * b * u**2
        + Kaup * au * p
        + Kpap * p * ap
        + Kp * p
        + Kbbb * b**3
        - (rho * g * gm * disp) * b
    )
    Nh = (
        Nauv * au * v
        + Naur * au * r
        + Nrar * r * ar
        + Nrav * r * av
        + Nbauv * b * abs(u * b)
        + Nbuar * b * u * ar
        + Nbuau * b * u * au
    )
    Xc = m * (r * v + xG * r**2 - zG * p * r)
    Yc = -m * u * r
    Kc = m * zG * u * r
    Nc = -m * xG * u * r

    forces = np.array([Xh + Xc + Xe, Yh + Yc + Ye, Kh + Kc + Ke, Nh + Nc + Ne, p, r])
    return np.linalg.solve(M, forces), U


class osv:
    """Offshore supply vessel with two tunnel and two azimuth thrusters."""

    def __init__(self) -> None:
        self.vessel = None
        self._current = oceanCurrents()

    def __call__(
        self,
        x: ArrayLike | None = None,
        ui: ArrayLike | None = None,
        Vc: float = 0.0,
        betaVc: float = 0.0,
        omega_powerBased: float = 1.0,
    ) -> tuple[Array, float, Array, dict, dict]:
        """Return ``(xdot, U, M, thrusters, vessel)``.

        ``x = [nu, eta]`` is referred to the point midships on the waterline, and
        ``ui = [n1, n2, n3, n4, alpha3, alpha4]`` holds the shaft speeds (rpm)
        and azimuth angles. Without ``x``, ``xdot`` is zero.
        """
        if (
            self.vessel is None
            or self.vessel["powerBased"]["omega_p"] != omega_powerBased
        ):
            vessel = computeManeuveringModel(loadVessel("supply.mat"), omega_powerBased)
            self.vessel = vessel
            self.r_bG = np.ravel(vessel["main"]["CG"])
            self.H = Hmtrx(self.r_bG)
            self.Hinv = Hmtrx(-self.r_bG)
            self.M = self.H.T @ vessel["M"] @ self.H
            Lpp = vessel["main"]["Lpp"]
            self.thrusters = {
                "K_max": np.array([400e3, 400e3, 420e3, 655e3]),  # N
                "n_max": np.array([140.0, 140, 150, 200]),  # rpm
                "l_x": np.array([37, 35, -Lpp / 2, -Lpp / 2]),
                "l_y": np.array([0.0, 0, 7, -7]),
            }
        vessel = self.vessel
        M = self.M.copy()
        thrusters = dict(self.thrusters)
        copy = {k: dict(v) if isinstance(v, dict) else v for k, v in vessel.items()}
        if x is None:
            return np.zeros(12), 0.0, M, thrusters, copy

        x = _states(x, 12)
        ui = _states(ui, 6, "u")
        nu, eta = x[:6], x[6:]
        nu_CG = self.H @ nu
        J, R, _ = eulerang(*eta[3:6])
        eta_CG = eta.copy()
        eta_CG[2] = eta[2] + (R @ self.r_bG)[2] - self.r_bG[2]
        U = np.linalg.norm(nu[:2])
        omega = nu[3:6]

        nu_c, nu_c_dot = self._current(Vc, betaVc, 0, eta[3:6], omega)
        nu_r = nu - nu_c
        nu_r_CG = nu_CG - nu_c

        hull = vessel["main"]
        zero = np.zeros((3, 3))
        CRB_CG = np.block(
            [
                [hull["m"] * Smtrx(omega), zero],
                [zero, -Smtrx(vessel["MRB"][3:, 3:] @ omega)],
            ]
        )
        CA_CG = m2c(vessel["MA"], nu_r_CG)

        u_r = nu_r_CG[0]
        Xuu = XuuITTC(u_r, hull["rho"], hull["Lpp"], hull["B"], hull["T"], hull["C_B"])
        base = vessel["D"]
        D = base.copy()
        D[0, 0] = base[0, 0] * np.exp(-3 * abs(u_r)) - Xuu * abs(u_r)
        kappa = np.ravel(vessel["powerBased"]["nonlinear_456"])
        for i in range(3, 6):
            D[i, i] = base[i, i] * (1 + kappa[i - 3] * abs(nu_r_CG[i]))
        tau_crossflow = crossFlowDrag(hull["Lpp"], hull["B"], hull["T"], nu_r)

        T_thr = thrConfig(["T", "T", ui[4], ui[5]], thrusters["l_x"], thrusters["l_y"])
        K_thr = thrusters["K_max"] / thrusters["n_max"] ** 2
        n = ui[:4]
        tau = T_thr @ (K_thr * np.abs(n) * n)
        tau_thr = np.array([tau[0], tau[1], 0, 0, 0, tau[2]])

        tau_CG = self.Hinv.T @ (tau_thr + tau_crossflow)
        nu_dot_CG = nu_c_dot + vessel["Minv"] @ (
            tau_CG - (CRB_CG + CA_CG + D) @ nu_r_CG - vessel["G"] @ eta_CG
        )
        xdot = np.concatenate((self.Hinv @ nu_dot_CG, J @ nu))
        return xdot, U, M, thrusters, copy
