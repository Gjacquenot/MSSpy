"""Feedback controllers ported from MSS ``GNC``.

Upstream keeps integrator and reference states in ``persistent`` variables. Here
each controller is a class: call the object with the upstream arguments, and
create a new object to reset it (MATLAB's ``clear``).
"""

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.linalg import solve_continuous_are

from ..library.kinematics import ssa

Array = NDArray[np.float64]


class headingAutopilot:
    """PID heading autopilot with a third-order reference model."""

    def __init__(self) -> None:
        self.z_int = 0.0
        self.a_d = 0.0
        self.r_d = 0.0
        self.psi_d = None  # set from the first heading

    def __call__(
        self,
        psi: float,
        r: float,
        psi_ref: float,
        r_max: float,
        M66: float,
        wn: float,
        zeta: float,
        h: float,
        wn_d: float | None = None,
        tauN_max: float | None = None,
    ) -> float:
        """Return the yaw moment ``tauN``."""
        if self.psi_d is None:
            self.psi_d = psi
        if wn_d is None:
            wn_d = wn / 20

        a_d_dot = (
            -(wn_d**3) * ssa(self.psi_d - psi_ref)
            - 3 * wn_d**2 * self.r_d
            - 3 * wn_d * self.a_d
        )
        Kp = M66 * wn**2
        Kd = M66 * 2 * zeta * wn
        Ki = 1 / 10 * Kp * wn

        e_psi = ssa(psi - self.psi_d)
        tauN = -Kp * e_psi - Kd * (r - self.r_d) - Ki * self.z_int

        integral_step = h * e_psi
        if tauN_max is not None and abs(tauN) >= tauN_max:
            if tauN * integral_step < 0:  # anti-windup
                integral_step = 0.0
            tauN = np.sign(tauN) * tauN_max

        self.z_int += integral_step
        self.psi_d += h * self.r_d
        self.r_d += h * self.a_d
        self.a_d += h * a_d_dot
        if abs(self.r_d) > r_max:
            self.r_d = np.sign(self.r_d) * r_max
        return float(tauN)


class integralSMCheading:
    """Integral sliding mode heading controller."""

    def __init__(self) -> None:
        self.psi_int = 0.0

    def __call__(
        self,
        psi: float,
        r: float,
        psi_d: float,
        r_d: float,
        a_d: float,
        K_d: float,
        K_sigma: float,
        lambda_: float,
        phi_b: float,
        K_nomoto: float,
        T_nomoto: float,
        h: float,
        delta_max: float | None = None,
    ) -> float:
        """Return the rudder angle ``delta``."""
        e_psi = ssa(psi - psi_d)
        e_r = r - r_d
        r_r_dot = a_d - 2 * lambda_ * e_r - lambda_**2 * e_psi
        r_r = r_d - 2 * lambda_ * e_psi - lambda_**2 * self.psi_int
        sigma = r - r_r

        switching = sigma / phi_b
        if abs(switching) > 1:
            switching = np.sign(sigma)
        delta = (
            T_nomoto * r_r_dot + r_r - K_d * sigma - K_sigma * switching
        ) / K_nomoto

        integral_step = h * e_psi
        if delta_max is not None and abs(delta) >= delta_max:
            if delta * integral_step / K_nomoto < 0:  # anti-windup
                integral_step = 0.0
            delta = np.sign(delta) * delta_max
        self.psi_int += integral_step
        return float(delta)


class PIDnonlinearMIMO:
    """Nonlinear MIMO PID controller for dynamic positioning."""

    def __init__(self) -> None:
        self.eta_d = None
        self.z_int = np.zeros(3)

    def __call__(
        self,
        eta: ArrayLike,
        nu: ArrayLike,
        eta_ref: ArrayLike,
        M: ArrayLike,
        wn: ArrayLike,
        zeta: ArrayLike,
        T_f: float,
        h: float,
    ) -> Array:
        """Return ``tau`` with 3 or 6 elements, matching the size of ``nu``."""
        eta = np.asarray(eta, dtype=float).ravel()
        nu = np.asarray(nu, dtype=float).ravel()
        eta_ref = np.asarray(eta_ref, dtype=float).ravel()
        M = np.asarray(M, dtype=float)
        six_dof = nu.size == 6
        if six_dof:
            dofs = [0, 1, 5]
            eta, nu, M = eta[dofs], nu[dofs], M[np.ix_(dofs, dofs)]
        if self.eta_d is None:
            self.eta_d = eta.copy()

        c, s = np.cos(eta[2]), np.sin(eta[2])
        R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        M_diag = np.diag(np.diag(M))
        Kp = M_diag * wn * wn
        Kd = M_diag * 2 * np.asarray(zeta) * wn
        Ki = 1 / 10 * Kp * wn

        e = eta - self.eta_d
        e[2] = ssa(e[2])
        tau = -R.T @ (Kp @ e + Ki @ self.z_int) - Kd @ nu

        self.z_int = self.z_int + h * e
        self.eta_d = self.eta_d + h * (eta_ref - self.eta_d) / T_f
        if six_dof:
            return np.array([tau[0], tau[1], 0, 0, 0, tau[2]])
        return tau


def lqtracker(
    A: ArrayLike, B: ArrayLike, C: ArrayLike, Q: ArrayLike, R: ArrayLike
) -> tuple[Array, Array]:
    """Return ``(G1, G2)`` of the LQ trajectory tracker u = G1 x + G2 y_d."""
    B = np.asarray(B, dtype=float)
    if B.ndim == 1:
        B = B[:, None]  # one input: B is a column
    A, C, Q, R = (np.atleast_2d(np.asarray(M, dtype=float)) for M in (A, C, Q, R))
    P = solve_continuous_are(A, B, C.T @ Q @ C, R)
    G1 = -np.linalg.solve(R, B.T @ P)
    G2 = -np.linalg.solve(R, B.T @ np.linalg.solve((A + B @ G1).T, C.T @ Q))
    return G1, G2
