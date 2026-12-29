"""Modeling functions ported from MSS ``LIBRARY/modeling``.

Upstream plotting options are not ported.
"""

from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..gnc.utils import rangeCheck
from ..hydro.drag import Hoerner, cylinderDrag
from . import wageningen_data as wag
from .constants import mssConstants
from .kinematics import Hmtrx, Smtrx

Array = NDArray[np.float64]


def _vector(a: ArrayLike) -> Array:
    return np.asarray(a, dtype=float).ravel()


# --- Rigid body and added mass -----------------------------------------------


def m2c(M: ArrayLike, nu: ArrayLike) -> Array:
    """Coriolis-centripetal matrix C(nu) of the inertia matrix ``M`` (3 or 6 DOF)."""
    M = np.asarray(M, dtype=float)
    M = 0.5 * (M + M.T)
    nu = _vector(nu)
    if nu.size == 6:
        nu1_dot = M[:3, :3] @ nu[:3] + M[:3, 3:] @ nu[3:]
        nu2_dot = M[:3, 3:].T @ nu[:3] + M[3:, 3:] @ nu[3:]
        return np.block(
            [
                [np.zeros((3, 3)), -Smtrx(nu1_dot)],
                [-Smtrx(nu1_dot), -Smtrx(nu2_dot)],
            ]
        )
    p = M @ nu
    return np.array([[0, 0, -p[1]], [0, 0, p[0]], [p[1], -p[0], 0]])


def _rigid_body(
    m: float, inertia: Array, nu2: ArrayLike, r_bG: ArrayLike
) -> tuple[Array, Array]:
    """Move the CG mass and Coriolis matrices to the point ``r_bG`` refers to."""
    zero = np.zeros((3, 3))
    MRB_CG = np.block([[m * np.eye(3), zero], [zero, inertia]])
    CRB_CG = np.block([[m * Smtrx(nu2), zero], [zero, -Smtrx(inertia @ _vector(nu2))]])
    H = Hmtrx(r_bG)
    return H.T @ MRB_CG @ H, H.T @ CRB_CG @ H


def rbody(
    m: float,
    R44: float,
    R55: float,
    R66: float,
    nu2: ArrayLike,
    r_bG: ArrayLike,
) -> tuple[Array, Array]:
    """Return ``(MRB, CRB)`` from mass, radii of gyration and CG position."""
    inertia = m * np.diag([R44**2, R55**2, R66**2])
    return _rigid_body(m, inertia, nu2, r_bG)


def _spheroid_inertia(a: float, b: float) -> tuple[float, float, float]:
    """Mass and moments of inertia of a water-filled prolate spheroid."""
    m = 4 / 3 * np.pi * mssConstants().rho_water * a * b**2
    return m, (2 / 5) * m * b**2, (1 / 5) * m * (a**2 + b**2)


def spheroid(
    a: float, b: float, nu2: ArrayLike, r_bG: ArrayLike
) -> tuple[Array, Array]:
    """Return ``(MRB, CRB)`` of a prolate spheroid with semi-axes ``a`` > ``b``."""
    m, Ix, Iy = _spheroid_inertia(a, b)
    return _rigid_body(m, np.diag([Ix, Iy, Iy]), nu2, r_bG)


def imlay61(a: float, b: float, nu: ArrayLike, r44: float = 0.0) -> tuple[Array, Array]:
    """Return ``(MA, CA)``: added mass of a prolate spheroid (Imlay 1961)."""
    if a < 0 or b < 0 or a <= b:
        raise ValueError("The semi-axes must satisfy a > b >= 0")
    m, Ix, Iy = _spheroid_inertia(a, b)
    e = np.sqrt(1 - (b / a) ** 2)
    log_ratio = np.log((1 + e) / (1 - e))
    alpha_0 = (2 * (1 - e**2) / e**3) * (0.5 * log_ratio - e)
    beta_0 = 1 / e**2 - (1 - e**2) / (2 * e**3) * log_ratio
    k1 = alpha_0 / (2 - alpha_0)
    k2 = beta_0 / (2 - beta_0)
    k_prime = (
        e**4
        * (beta_0 - alpha_0)
        / ((2 - e**2) * (2 * e**2 - (2 - e**2) * (beta_0 - alpha_0)))
    )
    MA = np.diag([m * k1, m * k2, m * k2, r44 * Ix, k_prime * Iy, k_prime * Iy])
    return MA, m2c(MA, nu)


def addedMassSurge(m: float, L: float, rho: float | None = None) -> tuple[float, float]:
    """Return ``(A11, A11 / m)``: approximate added mass in surge."""
    if rho is None:
        rho = mssConstants().rho_water
    nabla = m / rho
    A11 = 2.7 * rho * nabla ** (5 / 3) / L**2
    return A11, A11 / m


# --- Restoring forces and damping --------------------------------------------


def Gmtrx(
    nabla: float, A_wp: float, GMT: float, GML: float, x_F: float, r_bP: ArrayLike
) -> Array:
    """6x6 restoring matrix of a surface craft, referred to the point ``r_bP``."""
    constant = mssConstants()
    weight = constant.rho_water * constant.g
    G_CF = np.diag([0, 0, weight * A_wp, weight * nabla * GMT, weight * nabla * GML, 0])
    H_F = Hmtrx([x_F, 0, 0])
    G_CO = H_F.T @ G_CF @ H_F
    H_P = Hmtrx(-_vector(r_bP))
    return H_P.T @ G_CO @ H_P


def _restoring(
    W: float,
    B: float,
    r_bG: ArrayLike,
    r_bB: ArrayLike,
    k1: float,
    k2: float,
    k3: float,
) -> Array:
    """Restoring vector from the last row (k1, k2, k3) of the rotation matrix."""
    r_bG = _vector(r_bG)
    r_bB = _vector(r_bB)
    x, y, z = r_bG * W - r_bB * B
    return np.array(
        [
            -(W - B) * k1,
            -(W - B) * k2,
            -(W - B) * k3,
            -y * k3 + z * k2,
            -z * k1 + x * k3,
            -x * k2 + y * k1,
        ]
    )


def gvect(
    W: float, B: float, theta: float, phi: float, r_bG: ArrayLike, r_bB: ArrayLike
) -> Array:
    """Restoring forces of a submerged body from Euler angles (note theta first)."""
    cth = np.cos(theta)
    return _restoring(
        W, B, r_bG, r_bB, -np.sin(theta), cth * np.sin(phi), cth * np.cos(phi)
    )


def gRvect(W: float, B: float, R: ArrayLike, r_bG: ArrayLike, r_bB: ArrayLike) -> Array:
    """Restoring forces of a submerged body from the rotation matrix ``R``."""
    R = np.asarray(R, dtype=float)
    return _restoring(W, B, r_bG, r_bB, *R[2])


def Dmtrx(
    T_126: ArrayLike,
    zeta_45: ArrayLike,
    MRB: ArrayLike,
    MA: ArrayLike,
    hydrostatics: ArrayLike,
) -> Array:
    """6x6 linear damping matrix from time constants and damping ratios.

    ``hydrostatics`` is ``[W, *r_bG, *r_bB]`` for a submerged vehicle, or the
    6x6 restoring matrix G for a surface craft.
    """
    M = np.asarray(MRB, dtype=float) + np.asarray(MA, dtype=float)
    T1, T2, T6 = _vector(T_126)
    zeta4, zeta5 = _vector(zeta_45)
    hydrostatics = np.asarray(hydrostatics, dtype=float)

    if hydrostatics.ndim == 1:
        W = hydrostatics[0]
        BG = hydrostatics[3] - hydrostatics[6]  # r_bG[z] - r_bB[z]
        w4 = np.sqrt(W * BG / M[3, 3])
        w5 = np.sqrt(W * BG / M[4, 4])
        heave = M[2, 2] / T2  # same time constant in sway and heave
    else:
        w3 = np.sqrt(hydrostatics[2, 2] / M[2, 2])
        w4 = np.sqrt(hydrostatics[3, 3] / M[3, 3])
        w5 = np.sqrt(hydrostatics[4, 4] / M[4, 4])
        heave = M[2, 2] * 2 * 0.2 * w3  # heave damping ratio 0.2 for ships

    return np.diag(
        [
            M[0, 0] / T1,
            M[1, 1] / T2,
            heave,
            M[3, 3] * 2 * zeta4 * w4,
            M[4, 4] * 2 * zeta5 * w5,
            M[5, 5] / T6,
        ]
    )


def modalFromMDG(M: ArrayLike, D: ArrayLike, G: ArrayLike) -> tuple[float, ...]:
    """Modal properties of M nu_dot + D nu + G eta = 0.

    Return ``(T1, T2, T6, w3, w4, w5, zeta3, zeta4, zeta5, T3)``; entries
    without a matching mode are NaN.
    """
    M = np.asarray(M, dtype=float)
    D = np.asarray(D, dtype=float)
    G = np.asarray(G, dtype=float)
    if M.shape != (6, 6):
        raise ValueError("Expected 6x6 matrices")
    A = np.block(
        [
            [np.zeros((6, 6)), np.eye(6)],
            [-np.linalg.solve(M, G), -np.linalg.solve(M, D)],
        ]
    )
    values, vectors = np.linalg.eig(A)
    heave_restored = abs(G[2, 2]) > 1e-10 * max(1, np.linalg.norm(G))

    def assign(
        dofs: list[int], columns: ArrayLike, quantities: Sequence[Array]
    ) -> list[Array]:
        """Greedily pair each DOF with the mode it participates in the most."""
        results = [np.full(6, np.nan) for _ in quantities]
        magnitude = np.abs(vectors[np.ix_(dofs, columns)])
        for _ in range(min(magnitude.shape)):
            # column-major search, to break ties as MATLAB does
            row, col = np.unravel_index(np.argmax(magnitude.T), magnitude.T.shape)[::-1]
            if not np.isfinite(magnitude[row, col]):
                break
            for result, quantity in zip(results, quantities, strict=True):
                result[dofs[row]] = quantity[col]
            magnitude[row, :] = -np.inf
            magnitude[:, col] = -np.inf
        return results

    aperiodic = np.flatnonzero((np.abs(values.imag) < 1e-8) & (values.real < 0))
    (T,) = assign(
        [0, 1, 5] if heave_restored else [0, 1, 2, 5],
        aperiodic,
        [-1 / values[aperiodic].real],
    )

    oscillatory = np.flatnonzero(values.imag > 0)
    frequency = np.abs(values[oscillatory])
    w, zeta = assign(
        [2, 3, 4] if heave_restored else [3, 4],
        oscillatory,
        [frequency, -values[oscillatory].real / frequency],
    )
    result = (T[0], T[1], T[5], w[2], w[3], w[4], zeta[2], zeta[3], zeta[4], T[2])
    return tuple(float(value) for value in result)


# --- Lift, drag and propulsion -----------------------------------------------


def coeffLiftDrag(
    b: float, S: float, CD_0: float, alpha: ArrayLike, sigma: ArrayLike
) -> tuple[Array, Array]:
    """Return ``(CL, CD)`` for angle of attack ``alpha``.

    ``sigma`` blends the linear lift (0) with the flat-plate model (1).
    """
    alpha = np.asarray(alpha, dtype=float)
    sigma = np.asarray(sigma, dtype=float)
    AR = b**2 / S
    CL_alpha = np.pi * AR / (1 + np.sqrt(1 + (AR / 2) ** 2))
    CL = (1 - sigma) * CL_alpha * alpha + sigma * 2 * np.sign(alpha) * np.sin(
        alpha
    ) ** 2 * np.cos(alpha)
    CD = CD_0 + CL**2 / (np.pi * 0.3 * AR)  # Oswald efficiency factor 0.3
    return CL, CD


def forceLiftDrag(b: float, S: float, CD_0: float, alpha: float, U_r: float) -> Array:
    """6-DOF lift and drag forces at relative speed ``U_r``."""
    CL, CD = coeffLiftDrag(b, S, CD_0, alpha, 0)
    dynamic = 0.5 * mssConstants().rho_water * U_r**2 * S
    F_drag = dynamic * CD
    F_lift = dynamic * CL
    return np.array(
        [
            -np.cos(alpha) * F_drag + np.sin(alpha) * F_lift,
            0,
            -np.sin(alpha) * F_drag - np.cos(alpha) * F_lift,
            0,
            0,
            0,
        ]
    )


def crossFlowDrag(
    L: float,
    B: float,
    T: float,
    nu_r: ArrayLike,
    drag_model: str = "Hoerner",
) -> Array:
    """6-DOF cross-flow drag by strip theory."""
    nu_r = _vector(nu_r)
    if drag_model == "Hoerner":
        Cd_2D = Hoerner(B, T)
    elif drag_model == "cylinder":
        Cd_2D = cylinderDrag(L, B, nu_r)
    else:
        raise ValueError(f"Unsupported drag model {drag_model!r}")

    strips = 20
    dx = L / strips
    xL = -L / 2 + (np.arange(strips) + 0.5) * dx
    _, v_r, w_r, _, q, r = nu_r
    U_h = np.abs(v_r + xL * r) * (v_r + xL * r)
    U_v = np.abs(w_r - xL * q) * (w_r - xL * q)
    k = 0.5 * mssConstants().rho_water * Cd_2D * dx
    return np.array(
        [
            0,
            -k * T * U_h.sum(),
            -k * B * U_v.sum(),
            0,
            k * B * (xL * U_v).sum(),
            -k * T * (xL * U_h).sum(),
        ]
    )


def XuuITTC(
    u_r: float,
    rho: float,
    L: float,
    B: float,
    T: float,
    C_B: float | None = None,
) -> float:
    """Quadratic surge damping coefficient from the ITTC-1957 friction line."""
    if C_B is None:
        C_B = 0.65
    Re = max(L * abs(u_r) / 1e-6, 1e5)
    Cf = 0.075 / (np.log10(Re) - 2) ** 2
    S = 1.025 * L * (C_B * B + 1.7 * T)  # Mumford wetted area
    return float(-0.5 * rho * S * (1 + 0.1) * Cf)


def thrConfig(alpha: Sequence[str | float], l_x: ArrayLike, l_y: ArrayLike) -> Array:
    """3xr thruster configuration matrix.

    Each entry of ``alpha`` is "M" (main propeller), "T" (tunnel thruster) or
    the angle of an azimuth thruster.
    """
    l_x = _vector(l_x)
    l_y = _vector(l_y)
    T_thr = np.zeros((3, len(alpha)))
    for i, a in enumerate(alpha):
        if isinstance(a, str) and a == "M":
            T_thr[:, i] = [1, 0, -l_y[i]]
        elif isinstance(a, str) and a == "T":
            T_thr[:, i] = [0, 1, l_x[i]]
        else:
            c, s = np.cos(a), np.sin(a)
            T_thr[:, i] = [c, s, l_x[i] * s - l_y[i] * c]
    return T_thr


def wageningen(Ja: float, PD: float, AEAO: float, z: float) -> tuple[float, float]:
    """Return ``(KT, KQ)`` of a Wageningen B-series propeller."""

    def series(
        c: Sequence[float],
        s: Sequence[float],
        t: Sequence[float],
        u: Sequence[float],
        v: Sequence[float],
    ) -> float:
        return float(
            np.sum(
                np.array(c)
                * Ja ** np.array(s, dtype=float)
                * PD ** np.array(t, dtype=float)
                * AEAO ** np.array(u, dtype=float)
                * z ** np.array(v, dtype=float)
            )
        )

    KT = series(
        wag.WagCThrust_stuv,
        wag.WagThrust_s,
        wag.WagThrust_t,
        wag.WagThrust_u,
        wag.WagThrust_v,
    )
    KQ = series(
        wag.WagCTorque_stuv,
        wag.WagTorque_s,
        wag.WagTorque_t,
        wag.WagTorque_u,
        wag.WagTorque_v,
    )
    return KT, KQ


def GM_surfaced2submerged(
    I_waterplane: float,
    nabla: float,
    zn: float,
    T: float,
    zB_surface: float,
    zB_submerged: float,
    zG: float,
) -> tuple[float, float, float]:
    """Return ``(GM, BM, zB)`` during the transition from surfaced to submerged."""
    rangeCheck(zn, -10, 10000)  # depth (m)
    rangeCheck(T, 0, 100)  # draft (m)
    alpha = np.exp(-5 * (zn / T) ** 2)
    BM = alpha * (I_waterplane / nabla)
    zB = (1 - alpha) * zB_submerged + alpha * zB_surface
    GM = BM + (zG - zB)  # BG = -(zG - zB), z down
    return float(GM), float(BM), float(zB)
