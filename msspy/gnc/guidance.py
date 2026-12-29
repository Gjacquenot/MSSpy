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
    """LOS guidance for the course angle."""

    def __call__(
        self, x: float, y: float, Delta_h: float, R_switch: float, wpt: Waypoints
    ) -> tuple[float, float]:
        """Return ``(chi_ref, y_e)``."""
        pi_h, y_e = self._track(x, y, R_switch, wpt, Delta_h)
        return float(pi_h - np.arctan(y_e / Delta_h)), y_e


class ILOSpsi(_HorizontalLOS):
    """Integral LOS guidance for the heading angle."""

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
    """Adaptive LOS guidance for the heading angle."""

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
    """Adaptive LOS guidance for 3-D path following."""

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
    """Return ``(x_proj, y_proj, y_e)`` relative to the line from ref to target."""
    p1 = np.array([x_ref, y_ref], dtype=float)
    d = np.array([x_t, y_t], dtype=float) - p1
    x_proj, y_proj = p1 + d * (d @ (np.array([x, y]) - p1)) / (d @ d)
    pi_h = np.arctan2(d[1], d[0])
    y_e = -(x - x_proj) * np.sin(pi_h) + (y - y_proj) * np.cos(pi_h)
    return float(x_proj), float(y_proj), float(y_e)


def crosstrackWpt(
    x2: float, y2: float, x1: float, y1: float, x: float, y: float
) -> float:
    """Cross-track error relative to the leg from (x1, y1) to (x2, y2)."""
    pi_h = np.arctan2(y2 - y1, x2 - x1)
    return float(-(x - x1) * np.sin(pi_h) + (y - y1) * np.cos(pi_h))


def crosstrackWpt3D(p2: ArrayLike, p1: ArrayLike, p: ArrayLike) -> Array:
    """Position of ``p`` in the path frame of the 3-D leg from ``p1`` to ``p2``."""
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
    """Split every leg into ``multiplier`` equal parts."""
    t = np.arange(multiplier) / multiplier

    def densify(v: Array) -> Array:
        legs = v[:-1, None] * (1 - t) + v[1:, None] * t
        return np.append(legs.ravel(), v[-1])

    return Waypoints(densify(wpt.x), densify(wpt.y))
