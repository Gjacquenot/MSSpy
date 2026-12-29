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
    """PID heading autopilot with a third-order reference model.

    MATLAB documentation
    --------------------
    From ``GNC/headingAutopilot.m``:

    tauN = headingAutopilot(psi,r,psi_ref,r_max,M66,wn,zeta,h)
    tauN = headingAutopilot(psi,r,psi_ref,r_max,M66,wn,zeta,h,wn_d)
    tauN = headingAutopilot(psi,r,psi_ref,r_max,M66,wn,zeta,h,wn_d,tauN_max)
    SISO PID pole-placement algorithm (Fossen 2027, Algorithm 15.1) for
    heading control.

       d/dt z_int = ssa(psi - psi_d)

       tauN = -( Kp * ssa(psi - psi_d) + Ki * z_int ) - Kd * (r - r_d)

       Kp = M(6,6) * wn * wn,
       Kd = M(6,6) * 2 * zeta * wn
       Ki = 1/10 * Kp * wn

    The integral state z_int and reference states psi_d, r_d, and a_d are
    persistent. Reset them at the start of each simulation by calling:

       clear headingAutopilot;

    Inputs:
      psi     : Yaw angle (rad)
      r       : Yaw rate (rad/s)
      psi_ref : Desired yaw angle (rad)
      r_max   : Maximum desired yaw rate (rad/s)
      M66     : Moment of inertia including hydrodynamic moment of inertia in yaw
      wn      : Closed-loop natural frequency in yaw (rad/s)
      zeta    : Closed-loop relative damping ratio in yaw (-)
      h       : Sampling time (s)

    Optional inputs:
      wn_d     : Reference-model natural frequency (rad/s), default wn/20.
      tauN_max : Positive yaw moment limit (Nm), default Inf. A finite limit
                 enables anti-windup. Use [] to select a default.

    Output:
      tauN     : Autopilot yaw moment command (Nm)

    References:

      T. I. Fossen (2027). Handbook of Marine Craft Hydrodynamics and Motion
         Control, 3rd edition, John Wiley & Sons. Ltd., Chichester, UK.

    Original author: Thor I. Fossen
    Date:      2026-10-25
    Revisions:
      2026-11-06: The reference model state psi_d starts at the measured heading
                  instead of zero.
      2026-11-12: Add optional yaw moment saturation and anti-windup.
    """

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
    """Integral sliding mode heading controller.

    MATLAB documentation
    --------------------
    From ``GNC/integralSMCheading.m``:

    PID and integral sliding mode controller (SMC) for heading control. The
    yaw dynamics is modelled by

     psi_dot = r
     r_dot + (1 / T_yaw) * r = (K_nomoto / T_nomoto) * delta

    where delta is the rudder angle. The input gain, K_nomoto, is found from
    the steady-state condition, r_max = K_nomoto * delta_max, while T_nomoto
    is the time constant in yaw observed during steady turning.

    The heading autopilot (Equation 16.479 in Fossen 2027) sliding surface
    and control law are

      sigma = r-r_d + 2*lambda*ssa(psi-psi_d) + lambda^2 * integral(ssa(psi-psi_d))

      delta = (T_nomoto * r_r_dot + r_r - K_d * sigma
          - K_sigma*(sigma/phi_b)) / K_nomoto

    where lambda > 0, K_d > 0 (PID control), and K_sigma > 0 (SMC).
    The integral state psi_int is a persistent variable that should be cleared
    by adding:

       clear integralSMCheading

    on the top in the script calling integralSMCheading.m.

    Inputs:
      psi: yaw angle (rad)
      r: yaw rate(rad/s)
      psi_d: desired yaw angle (rad)
      r_d: desired yaw rate(rad/s)
      a_d: desired yaw acceleration (rad/s^2)
      K_d: PID control gain, multiplied with the sliding surface sigma
      K_sigma: SMC gain
      lambda: constant defining the dynamics on the sliding surface
      phi_b: boundary layer thickness
      K_nomto: Nomoto gain constant (1/s)
      T_nomto: Nomoto time constant (s)
      h: sampling time (s)
      delta_max: optional positive rudder angle limit (rad), default Inf.
                 A finite limit enables anti-windup. Use [] for the default.

    Outputs:
       delta: rudder angle

    Original author: Thor I. Fossen
    Date:      2024-02-09
    Revisions:
      2026-11-12: Add optional rudder saturation and anti-windup.
    """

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
    """Nonlinear MIMO PID controller for dynamic positioning.

    MATLAB documentation
    --------------------
    From ``GNC/PIDnonlinearMIMO.m``:

    tau = PIDnonlinearMIMO(eta,nu,eta_ref,M,wn,zeta,T_f,h)
    Nonlinear MIMO PID regulator for dynamic positioning (DP). For 3-DOF
    models (surge, sway, and yaw) the output is: tau = [tau1, tau2, tau6]'.
    In the general case, tau = [tau1, tau2, 0, 0, 0, tau6]', where

       e = [x - x_d; y - y_d; ssa(psi - psi_d)]
       z_int_dot = e,          where eta_d = 1 / (T_f * s + 1) * eta_ref

       tau = -R(psi)' * ( Kp * e + Ki * z_int ) - Kd * nu

       Kp = M_diag * wn * wn,                  M_diag = diag(diag(M))
       Kd = M_diag * 2 * zeta * wn
       Ki = 1/10 * Kp * wn

    is based on Algorithm 15.2, MIMO nonlinear PID Pole-Placement Algorithm,
    by Fossen (2027).

    Persistent variables:
    The setpoint eta_d and integral state z_int are persistent variables that
    should be cleared by adding:

       clear PIDnonlinearMIMO

    on the top in the script calling PIDnonlinearMIMO.m.

    Inputs:
      eta: generalized position vector, 3x1 (surge, sway, and yaw) or 6x1
      nu:  generalized velocity vector, 3x1 (surge, sway, and yaw) or 6x1
      eta_ref: vector [x_ref,y_ref,psi_ref] of setpoints in surge, sway, and yaw
      M: system inertia matrix, 3x3 (surge, sway, and yaw) or 6x6
      wn: closed-loop natural frequencies, scalar or diagonal matrix 3x3
      zeta: closed-loop relative damping ratios, scalar or diagonal matrix 3x3
      T_f: setpoint low-pass filter time constant (s)
      h: sampling time (s)

    Outputs:
       tau: generalized control force, 3x1 (surge, sway, and yaw) or 6x1

    Original author: Thor I. Fossen
    Date:      2 Sep 2023
    Revisions:
      2026-10-23 : The integral state accumulates the error with the yaw angle
                   wrapped to [-pi, pi), like the proportional term (E. Krizman)
      2026-11-06 : The setpoint filter state eta_d starts at the measured
                   position instead of the origin.
    """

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
    """Return ``(G1, G2)`` of the LQ trajectory tracker u = G1 x + G2 y_d.

    MATLAB documentation
    --------------------
    From ``GNC/lqtracker.m``:

    LQTRACKER  computes the LQ tracker gain matrices for LTI systems:
        dx/dt = Ax + Bu
        [G1,G2] = lqtracker(A,B,C,Q,R)   returns u = G1*x + G2*yd

    Original author: Thor I. Fossen
    Date: 16 June 2001
    Revisions: 9 June 2020 T. I. Fossen - removed disturbance FF
    """
    B = np.asarray(B, dtype=float)
    if B.ndim == 1:
        B = B[:, None]  # one input: B is a column
    A, C, Q, R = (np.atleast_2d(np.asarray(M, dtype=float)) for M in (A, C, Q, R))
    P = solve_continuous_are(A, B, C.T @ Q @ C, R)
    G1 = -np.linalg.solve(R, B.T @ P)
    G2 = -np.linalg.solve(R, B.T @ np.linalg.solve((A + B @ G1).T, C.T @ Q))
    return G1, G2
