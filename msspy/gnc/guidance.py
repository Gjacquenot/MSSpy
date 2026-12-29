"""Line-of-sight guidance ported from MSS ``GNC``.

Upstream keeps the active waypoint and parameter estimates in ``persistent``
variables. Here each law is a class: call the object with the upstream
arguments, and create a new object to reset it (MATLAB's ``clear``).

Waypoint indices are 0-based.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

Array = NDArray[np.float64]


@dataclass
class Waypoints:
    """Waypoint coordinates, the counterpart of ``wpt.pos`` in MATLAB."""

    x: ArrayLike
    y: ArrayLike
    z: ArrayLike | None = None

    def __post_init__(self) -> None:
        self.x = np.asarray(self.x, dtype=float).ravel()
        self.y = np.asarray(self.y, dtype=float).ravel()
        if self.z is not None:
            self.z = np.asarray(self.z, dtype=float).ravel()


def _check_parameters(
    R_switch: float, positions: Sequence[Array], *lookaheads: float
) -> None:
    segments = np.sqrt(sum(np.diff(p) ** 2 for p in positions))
    if R_switch > segments.min():
        raise ValueError("The distances between waypoints must be larger than R_switch")
    if R_switch < 0:
        raise ValueError("R_switch must be larger than zero")
    if any(delta < 0 for delta in lookaheads):
        raise ValueError("The look-ahead distances must be larger than zero")


def _next_waypoint(wpt: Waypoints, k: int) -> tuple[float, float]:
    """Waypoint after ``k``, extending the last leg far beyond the end."""
    if k < wpt.x.size - 1:
        return wpt.x[k + 1], wpt.y[k + 1]
    bearing = np.arctan2(wpt.y[-1] - wpt.y[-2], wpt.x[-1] - wpt.x[-2])
    return wpt.x[-1] + 1e10 * np.cos(bearing), wpt.y[-1] + 1e10 * np.sin(bearing)


class _HorizontalLOS:
    """Waypoint switching shared by the horizontal-plane guidance laws."""

    def __init__(self) -> None:
        self.k = None
        self.xk = self.yk = 0.0

    def _track(
        self, x: float, y: float, R_switch: float, wpt: Waypoints, delta: float
    ) -> tuple[float, float]:
        """Return ``(pi_h, y_e)`` of the active leg, then switch leg if due."""
        if self.k is None:
            _check_parameters(R_switch, (wpt.x, wpt.y), delta)
            self.k = 0
            self.xk, self.yk = wpt.x[0], wpt.y[0]
        xk_next, yk_next = _next_waypoint(wpt, self.k)
        pi_h = np.arctan2(yk_next - self.yk, xk_next - self.xk)
        x_e = (x - self.xk) * np.cos(pi_h) + (y - self.yk) * np.sin(pi_h)
        y_e = -(x - self.xk) * np.sin(pi_h) + (y - self.yk) * np.cos(pi_h)
        d = np.hypot(xk_next - self.xk, yk_next - self.yk)
        if d - x_e < R_switch and self.k < wpt.x.size - 1:
            self.k += 1
            self.xk, self.yk = xk_next, yk_next
        return float(pi_h), float(y_e)


class LOSchi(_HorizontalLOS):
    """LOS guidance for the course angle.

    MATLAB documentation
    --------------------
    From ``GNC/LOSchi.m``:

    [chi_ref, y_e]  = LOSchi(x, y, Delta_h, R_switch, wpt)
    LOSchi computes the desired course angle, chi_ref, and cross-track
    error, y_e, for paths that consist of straight lines connecting waypoints
    (wpt.pos.x, wpt.pos.y). The desired course angle is computed using the
    adaptive LOS (ALOS) guidance law

     chi_ref[k] = pi_h - atan( y_e[k] / Delta_h )

    where pi_h is the path-tangential (azimuth) angle with respect to the
    North axis and y_e is the cross-track error. To handle steps in the course
    angle command, chi_ref, due to waypoint switching, the following observer
    should be used:

     [chi_d, omega_chi_d] = LOSobserver(chi_d,omega_chi_d,chi_ref,h,K_f)

    where chi_d is the desired course angle and omega_chi_d is the desired
    course rate.

    Initialization:
      The active waypoint (xk, yk) where k = 1,2,...,n is a persistent
      integer should be initialized to the first waypoint, k = 1, using
      >> clear LOSchi

    Inputs:
      (x,y):    craft North-East positions (m)
      Delta_h:  positive look-ahead distance (m)
      R_switch: go to next waypoint when the along-track distance x_e
                is less than R_switch (m)
      wpt.pos.x = [x1, x2,..,xn]': array of waypoints expressed in NED (m)
      wpt.pos.y = [y1, y2,..,yn]': array of waypoints expressed in NED (m)

    Feasibility criterion:
      The switching parameter R_switch > 0 must satisfy, R_switch < dist,
      where dist is the distance between the two waypoints at k and k+1:
        dist = sqrt(   ( wpt.pos.x(k+1) - wpt.pos.x(k) )^2
                     + ( wpt.pos.y(k+1) - wpt.pos.y(k) )^2 )
    Outputs:
       chi_ref: LOS course angle (rad)
       y_e:     cross-track error (m)

    For heading control use the functions ILOSpsi.m and ALOSpsi.m.
    See also: crosstracHermiteLOS.m

    Ref. Fossen, T. I. (2027). Handbook of Marine Craft Hydrodynamics and
    Motion Control, 3rd ed., John Wiley & Sons Ltd., Chichester, UK.

    Original author: Thor I. Fossen
    Date:      2021-06-21
    Revisions: 2024-04-01 - Added compatibility to LOSobserver.m
    """

    def __call__(
        self, x: float, y: float, Delta_h: float, R_switch: float, wpt: Waypoints
    ) -> tuple[float, float]:
        """Return ``(chi_ref, y_e)``."""
        pi_h, y_e = self._track(x, y, R_switch, wpt, Delta_h)
        return float(pi_h - np.arctan(y_e / Delta_h)), y_e


class ILOSpsi(_HorizontalLOS):
    """Integral LOS guidance for the heading angle.

    MATLAB documentation
    --------------------
    From ``GNC/ILOSpsi.m``:

    function [psi_ref, y_e] = ILOSpsi(x,y,Delta_h,kappa,h,R_switch,wpt)
    computes the desired heading angle, psi_ref, and cross-track error y_e,
    for paths that consist of straight lines connecting waypoints
    (wpt.pos.x, wpt.pos.y). The desired heading angle computed using the
    classical ILOS guidance law by Børhaug et al. (2008),

     psi_d[k] = pi_h - atan( Kp * (y_e[k] + kappa * y_int[k]) ), Kp = 1/Delta

     y_int[k+1] = y_int[k+1] + h * Delta_h ...
          * y_e[k] / ( Delta_h^2 + ( y_e[k] + kappa * y_int[k] )^2 )

    where pi_h is the path-tangential (azimuth) angle with respect to the
    North axis and y_e is the cross-track error. To handle steps in the yaw
    angle command, psi_ref, due to waypoint switching, the following observer
    should be used:

     [psi_d, r_d] = LOSobserver(psi_d, r_d, psi_ref, h, K_f)

    where psi_d is the desired yaw angle and r_d is the desired yaw rate r_d.

    Initialization:
      The active waypoint (xk, yk) where k = 1,2,...,n is a persistent
      integer should be initialized to the first waypoint, k = 1, using
      >> clear ILOSpsi

    Inputs:
      (x,y): craft North-East positions (m)
      Delta_h: positive look-ahead distance (m), (typically 5-20 m)
      kappa: positive integral gain constant, Ki = kappa * Kp
      h: sampling time (s)
      R_switch: go to next waypoint when the along-track distance x_e
                is less than R_switch (m)
      wpt.pos.x = [x1, x2,..,xn]' array of waypoints expressed in NED (m)
      wpt.pos.y = [y1, y2,..,yn]' array of waypoints expressed in NED (m)

    Feasibility criterion:
      The switching parameter R_switch > 0 must satisfy, R_switch < dist,
      where dist is the distance between the two waypoints at k and k+1:
        dist = sqrt(   ( wpt.pos.x(k+1) - wpt.pos.x(k) )^2
                     + ( wpt.pos.y(k+1) - wpt.pos.y(k) )^2 )
    Outputs:
       psi_ref: LOS heading angle (rad)
       y_e:     cross-track error (m)

    Reference:
      E. Børhaug, A. Pavlov and K. Y. Pettersen (2008). Integral LOS
      Control for Path Following of Underactuated Marine Surface Vessels in the
      presence of Constant Ocean Currents. Proc. of the 47th IEEE Conference
      on Decision and Control, pp. 4984-4991, Cancun, Mexico.

    For course control use the functions LOSchi.m and ILOSchi.m.
    See also: SIMotter.m
    for example implementations using an Otter USV.

    Original author: Thor I. Fossen
    Date:      2021-06-21
    Revisions: 2022-06-26 - Use constant bearing when last wpt is reached
               2022-10-17 - Added filter/observer for psi_d to avoid steps
               2024-04-01 - Added compatibility to LOSobserver.m
    """

    def __init__(self) -> None:
        super().__init__()
        self.y_int = 0.0

    def __call__(
        self,
        x: float,
        y: float,
        Delta_h: float,
        kappa: float,
        h: float,
        R_switch: float,
        wpt: Waypoints,
    ) -> tuple[float, float]:
        """Return ``(psi_ref, y_e)``."""
        pi_h, y_e = self._track(x, y, R_switch, wpt, Delta_h)
        lateral = y_e + kappa * self.y_int
        psi_ref = pi_h - np.arctan(lateral / Delta_h)
        self.y_int += h * Delta_h * y_e / (Delta_h**2 + lateral**2)
        return float(psi_ref), y_e


class ALOSpsi(_HorizontalLOS):
    """Adaptive LOS guidance for the heading angle.

    MATLAB documentation
    --------------------
    From ``GNC/ALOSpsi.m``:

    function [psi_ref,y_e] = ALOSpsi(x,y,Delta_h,gamma_h,h,R_switch,wpt)
    ALOSpsi computes the desired heading angle, psi_ref, and cross-track
    error, y_e, for paths that consist of straight lines connecting waypoints
    (wpt.pos.x, wpt.pos.y). The desired heading angle is computed using the
    adaptive LOS (ALOS) guidance law by Fossen (2023),

     psi_ref[k] = pi_h - beta_hat[k] - atan( y_e[k] / Delta_h )

     beta_hat[k+1] = beta_hat[k] + h * gamma_h * Delta_h * ...
          y_e[k] / sqrt( Delta_h^2 + y_e[k]^2 )

    where pi_h is the path-tangential (azimuth) angle with respect to the
    North axis and y_e is the cross-track error. To handle steps in the yaw
    angle command, psi_ref, due to waypoint switching, the following observer
    should be used:

     [psi_d, r_d] = LOSobserver(psi_d, r_d, psi_ref, h, K_f)

    where psi_d is the desired yaw angle and r_d is the desired yaw rate r_d.

    Initialization:
      The active waypoint (xk, yk) where k = 1,2,...,n is a persistent
      integer should be initialized to the first waypoint, k = 1, using
      >> clear ALOSpsi

    Inputs:
      (x,y): craft North-East positions (m)
      Delta_h: positive look-ahead distance (m), (typically 5-20 m)
      gamma_h: positive adaptive gain constant, (typically 0.001)
      h: sampling time (s)
      R_switch: go to next waypoint when the along-track distance x_e
                is less than R_switch (m)
      wpt.pos.x = [x1, x2,..,xn]' array of waypoints expressed in NED (m)
      wpt.pos.y = [y1, y2,..,yn]' array of waypoints expressed in NED (m)

    Feasibility criterion:
      The switching parameter R_switch > 0 must satisfy, R_switch < dist,
      where dist is the distance between the two waypoints at k and k+1:
        dist = sqrt(   ( wpt.pos.x(k+1) - wpt.pos.x(k) )^2
                     + ( wpt.pos.y(k+1) - wpt.pos.y(k) )^2 )
    Outputs:
       psi_ref:    LOS heading angle (rad)
       y_e:        Cross-track error (m)
       beta_c_hat: Estimate of crab angle (rad)
       k_active:   Index for active waypoint

    Reference:
      T. I. Fossen (2023). An Adaptive Line-of-sight (ALOS) Guidance Law
      for Path Following of Aircraft and Marine Craft. IEEE Transactions on
      Control Systems Technology 31(6),2887-2894.
      https://doi.org/10.1109/TCST.2023.3259819

    For course control use the functions LOSchi.m and ILOSchi.m.
    See also: SIMotter.m
    for example implementations using an Otter USV.

    Original author: Thor I. Fossen
    Date:      2023-03-23
    Revisions:
      2024-04-01 - Added compatibility to LOSobserver.m
      2025-12-07 - Added optional outputs beta_c_hat and k_active
    """

    def __init__(self) -> None:
        super().__init__()
        self.beta_hat = 0.0

    def __call__(
        self,
        x: float,
        y: float,
        Delta_h: float,
        gamma_h: float,
        h: float,
        R_switch: float,
        wpt: Waypoints,
    ) -> tuple[float, float, float, int]:
        """Return ``(psi_ref, y_e, beta_c_hat, k_active)``."""
        pi_h, y_e = self._track(x, y, R_switch, wpt, Delta_h)
        beta_c_hat = self.beta_hat
        psi_ref = pi_h - beta_c_hat - np.arctan(y_e / Delta_h)
        self.beta_hat += h * gamma_h * Delta_h * y_e / np.sqrt(Delta_h**2 + y_e**2)
        return float(psi_ref), y_e, float(beta_c_hat), self.k


def _projection(theta_hat: float, tau: float, M_theta: float) -> float:
    """Keep a parameter estimate within about ``M_theta``."""
    M_theta_hat = M_theta + 0.001
    if abs(theta_hat) > M_theta and theta_hat * tau > 0:
        c = min(1, (theta_hat**2 - M_theta**2) / (M_theta_hat**2 - M_theta**2))
        return (1 - c) * tau
    return tau


class ALOS3D:
    """Adaptive LOS guidance for 3-D path following.

    MATLAB documentation
    --------------------
    From ``GNC/ALOS3D.m``:

    function [psi_ref, theta_ref, y_e, z_e, alpha_c_hat, beta_c_hat] = ...
    ALOS3D(x,y,z,Delta_h,Delta_v,gamma_h,gamma_v,M_theta,h,R_switch,wpt)
    computes the desired heading angle psi_d and pitch angle theta_d when
    the path is a straight line segment going through the waypoints
    (wpt.pos.x,wpt.pos.y,wpt.pos.z). The desired heading and pitch angles are
    computed using the adaptive LOS (ALOS) guidance law by Fossen and Aguiar
    (2024) where

      theta_ref[k] = pi_v + alpha_hat[k] + atan( z_e[k] / Delta_v )
      psi_ref[k]   = pi_h - beta_hat[k]  - atan( y_e[k] / Delta_h )

      alpha_hat[k+1] = gamma_v * Delta_v / ...
          sqrt( Delta_v^2 + z_e[k]^2 ) * Proj( alpha_hat, z_e[k] )
      beta_hat[k+1]  = gamma_h * Delta_h / ...
          sqrt( Delta_h^2 + y_e[k]^2 ) * Proj( beta_hat, y_e[k] )

    To handle steps in the pitch and yaw angle commands, theta_ref and psi_ref,
    due to waypoint switching, the following observers should be used:

     [theta_d, q_d] = LOSobserver(theta_d, q_d, theta_ref, h, K_f)
     [psi_d, r_d]   = LOSobserver(psi_d, r_d, psi_ref, h, K_f)

    The NED tracking errors are rotated an azimuth angle pi_h about the
    z-axis and an elevation angle pi_v about the resulting y-axis from the
    first rotation using

      e = Ry' * Rz' * [x-xk, y-yk, z-zk]'

    Initialization:
      The active waypoint (xk, yk, zk) where k = 1,2,...,n is a persistent
      integer should be initialized to the first waypoint, k = 1, using
      >> clear ALOS3D
    ,
    Inputs:
      (x,y,z):  craft North-East-Down positions (m)
      Delta_h:  positive look-ahead distance, horizontal plane (m)
      Delta_v:  positive look-ahead distance, vertical plane (m)
      gamma_h:  positive parameter adaptation gain, horizontal plane
      gamma_v:  positive parameter adaptation gain, vertical plane
      M_theta:  maximum parameter: abs(alpha_c) < M_theta, abs(beta_c) < M_theta
      h:        sampling time (s)
      R_switch: go to next waypoint when the inside the circle of radius R_switch (m)
      wpt.pos.x = [x1, x2,..,xn]' array of waypoints expressed in NED (m)
      wpt.pos.y = [y1, y2,..,yn]'
      wpt.pos.z = [z1, z2,..,zn]'

    Feasibility criterion:
      The switching parameter R_switch > 0 must satisfy, R_switch < dist,
      where dist is the distance between the two waypoints at k and k+1:
         dist = sqrt(  ( wpt.pos.x(k+1) - wpt.pos.x(k))^2
                     + ( wpt.pos.y(k+1) - wpt.pos.y(k))^2 )
                     + ( wpt.pos.z(k+1) - wpt.pos.z(k))^2 );
    Outputs:
       psi_ref:     LOS heading angle (rad)
       theta_ref:   LOS pitch angle (rad)
       y_e:         cross-track error (m)
       z_e:         vertical-track error (m)
       alpha_c_hat: estimate of alpha_c (rad)
       beta_c_hat:  estimate of beta_c (rad)

    Reference:
    T. I. Fossen and P. Aguiar (2024). A Uniform Semiglobal Exponential
    Stable Adaptive Line-of-Sight (ALOS) Guidance Law for 3-D Path Following.
    Automatica 163, 111556. doi.org/10.1016/j.automatica.2024.111556

    Original author: Thor I. Fossen
    Date:      2022-10-16
    Revisions: 2024-04-01 - Added compatibility to LOSobserver.m
    """

    def __init__(self) -> None:
        self.k = None
        self.xk = self.yk = self.zk = 0.0
        self.alpha_hat = 0.0
        self.beta_hat = 0.0

    def __call__(
        self,
        x: float,
        y: float,
        z: float,
        Delta_h: float,
        Delta_v: float,
        gamma_h: float,
        gamma_v: float,
        M_theta: float,
        h: float,
        R_switch: float,
        wpt: Waypoints,
    ) -> tuple[float, float, float, float, float, float]:
        """Return ``(psi_ref, theta_ref, y_e, z_e, alpha_c_hat, beta_c_hat)``."""
        if self.k is None:
            _check_parameters(R_switch, (wpt.x, wpt.y, wpt.z), Delta_h, Delta_v)
            self.k = 0
            self.xk, self.yk, self.zk = wpt.x[0], wpt.y[0], wpt.z[0]
        last = wpt.x.size - 1
        xk_next, yk_next = _next_waypoint(wpt, self.k)
        zk_next = wpt.z[min(self.k + 1, last)]

        dx, dy, dz = xk_next - self.xk, yk_next - self.yk, zk_next - self.zk
        pi_h = np.arctan2(dy, dx)
        pi_v = np.arctan2(-dz, np.hypot(dx, dy))
        ch, sh = np.cos(pi_h), np.sin(pi_h)
        cv, sv = np.cos(pi_v), np.sin(pi_v)
        Rz = np.array([[ch, -sh, 0], [sh, ch, 0], [0, 0, 1]])
        Ry = np.array([[cv, 0, sv], [0, 1, 0], [-sv, 0, cv]])
        _, y_e, z_e = Ry.T @ Rz.T @ np.array([x - self.xk, y - self.yk, z - self.zk])

        d = np.sqrt((xk_next - x) ** 2 + (yk_next - y) ** 2 + (zk_next - z) ** 2)
        if d < R_switch and self.k < last:
            self.k += 1
            self.xk, self.yk, self.zk = xk_next, yk_next, zk_next

        alpha_c_hat, beta_c_hat = self.alpha_hat, self.beta_hat
        psi_ref = pi_h - beta_c_hat - np.arctan(y_e / Delta_h)
        theta_ref = pi_v + alpha_c_hat + np.arctan(z_e / Delta_v)

        self.alpha_hat += (
            h
            * gamma_v
            * Delta_v
            / np.sqrt(Delta_v**2 + z_e**2)
            * _projection(self.alpha_hat, z_e, M_theta)
        )
        self.beta_hat += (
            h
            * gamma_h
            * Delta_h
            / np.sqrt(Delta_h**2 + y_e**2)
            * _projection(self.beta_hat, y_e, M_theta)
        )
        outputs = (psi_ref, theta_ref, y_e, z_e, alpha_c_hat, beta_c_hat)
        return tuple(float(value) for value in outputs)


def crosstrack(
    x_t: float, y_t: float, x_ref: float, y_ref: float, x: float, y: float
) -> tuple[float, float, float]:
    """Return ``(x_proj, y_proj, y_e)`` relative to the line from ref to target.

    MATLAB documentation
    --------------------
    From ``GNC/crosstrack.m``:

    [x_proj, y_proj, y_e] = crosstrack(x_t, y_t, x_ref, y_ref, x, y, flag) computes
    the coordinate origin (x_proj, y_proj) of the path-tangential reference frame,
    obtained as the orthogonal projection of the craft position (x, y) onto
    the straight-line path from (x_ref, y_ref) to (x_t, y_t). The cross-track
    error y_e for a craft located at (x, y) is the signed distance from the path.

    Inputs:
      (x_t, y_t)          : North-East target positions
      (x_ref, y_ref)      : North-East reference positions
      (x, y)              : Craft North-East positions
      flag (optionally)   : 1 to plot the geometry, else no plot

    Outputs:
      (x_proj, y_proj)    : Origin of path-tangential frame expressed in NED
      y_e                 : Cross-track error

    Usage:
      [x_proj, y_proj, ye] = crosstrack(150, 300, 0, 0, 80, 30, 1)  % Plot geometry
      [x_proj, y_proj, ye] = crosstrack(150, 300, 0, 0, 80, 30)     % No plot

    For GNC applications it is not necessary to compute (xp, yp) implying
    that visualization and matrix inversion can be avoided. Hence, it is
    recommended to use the computationally more efficient functions:

      2-D waypoints: crosstrackWpt(x2, y2, x1, y1, x, y)
      3-D waypoints: crosstrackWpt3([x2, y2, z2], [x1, y1, z1], [x, y, z])

    Original author: Thor I. Fossen
    Date:      2020-07-10
    Revisions:
      2020-10-06 - Fixed minor typos
      2025-05-06 - Replaced matrix inversion method with orthogonal projection
    """
    p1 = np.array([x_ref, y_ref], dtype=float)
    d = np.array([x_t, y_t], dtype=float) - p1
    x_proj, y_proj = p1 + d * (d @ (np.array([x, y]) - p1)) / (d @ d)
    pi_h = np.arctan2(d[1], d[0])
    y_e = -(x - x_proj) * np.sin(pi_h) + (y - y_proj) * np.cos(pi_h)
    return float(x_proj), float(y_proj), float(y_e)


def crosstrackWpt(
    x2: float, y2: float, x1: float, y1: float, x: float, y: float
) -> float:
    """Cross-track error relative to the leg from (x1, y1) to (x2, y2).

    MATLAB documentation
    --------------------
    From ``GNC/crosstrackWpt.m``:

    y_e = crosstrackWpt(x2, y2, x1, y1, x, y) computes the signed cross-track
    error y_e for a craft located at the North-East position (x, y) relative
    to the straight-line path from waypoint (x1, y1) to waypoint (x2, y2).

    Inputs:
      (x1, y1) : Start waypoint expressed in NED
      (x2, y2) : End waypoint expressed in NED
      (x, y)   : Craft position expressed in NED

    Output:
      y_e      : Signed cross-track error

    See also crosstrack, which additionally computes the orthogonal % projection
    (x_p, y_p) of the craft position onto the path. This point defines the origin
    of the path-tangential reference frame.

    Input:    (x1,y1) and (x2,y2): Waypoints  expressed in NED
              (x,y): Craft North-East positions

    Outputs:  y_e: Cross-track error expressed in NED

    See also [x_proj, y_proj, y_e] = crosstrack(x_t, y_t, x_ref, y_ref, x, y, flag),
    which computes the coordinate origin (x_proj, y_proj) of the path-tangential
    reference frame, and the cross-track error y_e.

    Original author: Thor I. Fossen
    Date:      2020-10-06
    Revisions:
    """
    pi_h = np.arctan2(y2 - y1, x2 - x1)
    return float(-(x - x1) * np.sin(pi_h) + (y - y1) * np.cos(pi_h))


def crosstrackWpt3D(p2: ArrayLike, p1: ArrayLike, p: ArrayLike) -> Array:
    """Position of ``p`` in the path frame of the 3-D leg from ``p1`` to ``p2``.

    MATLAB documentation
    --------------------
    From ``GNC/crosstrackWpt3D.m``:

    p_e = crosstrackWpt3D(p2, p1, p) computes the 3-D tracking-error vector

      p_e = R_y' * R_z' * (p - p1)

    expressed in the path-tangential reference frame P for a craft located at
    the NED position p = [x y z]', where the path is the straight line from
    waypoint p1 = [x1 y1 z1]' to waypoint p2 = [x2 y2 z2]'. The waypoints are
    expressed in NED.

    Inputs:
      p1 = [x1 y1 z1]' : Start waypoint expressed in NED
      p2 = [x2 y2 z2]' : End waypoint expressed in NED
      p  = [x y z]'    : Craft position expressed in NED

    Output:
      p_e = [x_e y_e z_e]' : Along-, cross-, and vertical-track errors
                             expressed in the path-tangential frame P

    Original author: Thor I. Fossen
    Date:      2023-10-03
    Revisions:
      2026-10-23 : Corrected the sign of R_z(2,1), which made R_z a non-rotation
                   for a path that is not along the x axis (E. Krizman)
    """
    p1, p2, p = (np.asarray(v, dtype=float).ravel() for v in (p1, p2, p))
    e_x, e_y, e_z = p2 - p1
    pi_h = np.arctan2(e_y, e_x)
    pi_v = np.arctan2(-e_z, np.hypot(e_x, e_y))
    ch, sh = np.cos(pi_h), np.sin(pi_h)
    cv, sv = np.cos(pi_v), np.sin(pi_v)
    R_z = np.array([[ch, -sh, 0], [sh, ch, 0], [0, 0, 1]])
    R_y = np.array([[cv, 0, sv], [0, 1, 0], [-sv, 0, cv]])
    return R_y.T @ R_z.T @ (p - p1)


def addIntermediateWaypoints(wpt: Waypoints, multiplier: int) -> Waypoints:
    """Split every leg into ``multiplier`` equal parts.

    MATLAB documentation
    --------------------
    From ``GNC/addIntermediateWaypoints.m``:

    The function addIntermediateWaypoints adds intermediate waypoints along
    the line segments between given waypoints for better resolution.

    Inputs:
      wpt       - A struct containing fields `pos.x` and `pos.y` that are vectors
                  of x and y coordinates of waypoints.
      multiplier- Number of segments each original segment should be divided into.

    Outputs:
      dense_wpt - A struct containing fields `pos.x` and `pos.y` with the new,
                  denser set of waypoints.

    Original author: Thor I. Fossen
    Date:      2024-04-21
    Revisions:
      None
    """
    t = np.arange(multiplier) / multiplier

    def densify(v: Array) -> Array:
        legs = v[:-1, None] * (1 - t) + v[1:, None] * t
        return np.append(legs.ravel(), v[-1])

    return Waypoints(densify(wpt.x), densify(wpt.y))
