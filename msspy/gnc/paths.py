"""Path generation ported from MSS ``GNC``.

Sample indices are 0-based. Upstream plotting options are not ported.
"""

from collections.abc import Sequence
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..library.kinematics import ssa
from .guidance import Waypoints

Array = NDArray[np.float64]


class PiecewisePolynomial:
    """The counterpart of MATLAB's ``mkpp``/``ppval`` structure.

    ``coefs`` holds one row per interval, highest power first. Values outside
    the breaks are extrapolated from the end intervals.
    """

    def __init__(self, breaks: ArrayLike, coefs: ArrayLike) -> None:
        self.breaks = np.asarray(breaks, dtype=float)
        self.coefs = np.asarray(coefs, dtype=float)

    def __call__(self, x: ArrayLike) -> Array:
        x = np.asarray(x, dtype=float)
        i = np.searchsorted(self.breaks, x, side="right") - 1
        i = np.clip(i, 0, len(self.coefs) - 1)
        s = x - self.breaks[i]
        result = np.zeros_like(s)
        for column in range(self.coefs.shape[1]):
            result = result * s + self.coefs[i, column]
        return result

    def derivative(self) -> "PiecewisePolynomial":
        order = self.coefs.shape[1]
        powers = np.arange(order - 1, 0, -1)
        return PiecewisePolynomial(self.breaks, self.coefs[:, :-1] * powers)


class HermitePath(NamedTuple):
    w_path: Array
    x_path: Array
    y_path: Array
    dx_path: Array
    dy_path: Array
    pi_h: Array
    pp_x: PiecewisePolynomial
    pp_y: PiecewisePolynomial
    N_forward: int
    kappa: Array


def hermiteSpline(wpt: Waypoints, Umax: float, h: float) -> HermitePath:
    """Cubic Hermite path through the waypoints, sampled for speed ``Umax``."""
    for name, value in (("Umax", Umax), ("h", h)):
        if not (np.isfinite(value) and value > 0):
            raise ValueError(f"{name} must be a positive, finite scalar")
    if wpt.x.size != wpt.y.size or wpt.x.size < 2:
        raise ValueError("At least two waypoints (x, y) are required")
    points = np.column_stack((wpt.x, wpt.y))
    if not np.all(np.isfinite(points)):
        raise ValueError("Waypoints must be finite")
    segments = np.diff(points, axis=0)
    lengths = np.hypot(segments[:, 0], segments[:, 1])
    if np.any(lengths == 0):
        raise ValueError("Consecutive waypoints must be distinct")
    directions = segments / lengths[:, None]
    tangents = np.vstack(
        (directions[:1], directions[:-1] + directions[1:], directions[-1:])
    )
    norms = np.hypot(tangents[:, 0], tangents[:, 1])
    if np.any(norms < 1e-12):
        raise ValueError("Direction reversals require additional waypoints")
    tangents = tangents / norms[:, None]

    path_length = lengths.sum()
    N_interval = int(np.floor(path_length / Umax / h)) + 1
    N_forward = int(np.floor(Umax / (path_length / N_interval) + 0.5))
    w_path = np.linspace(0, N_interval, N_interval + 1)
    breaks = np.concatenate(([0], np.cumsum(lengths))) * (N_interval / path_length)
    tangents = tangents * (path_length / N_interval)

    widths = np.diff(breaks)[:, None]
    slopes = segments / widths
    cubic = (tangents[:-1] + tangents[1:] - 2 * slopes) / widths**2
    quadratic = (3 * slopes - 2 * tangents[:-1] - tangents[1:]) / widths
    coefficients = np.stack((cubic, quadratic, tangents[:-1], points[:-1]), axis=2)
    pp_x = PiecewisePolynomial(breaks, coefficients[:, 0, :])
    pp_y = PiecewisePolynomial(breaks, coefficients[:, 1, :])

    pp_dx, pp_dy = pp_x.derivative(), pp_y.derivative()
    dx_path, dy_path = pp_dx(w_path), pp_dy(w_path)
    ddx_path, ddy_path = pp_dx.derivative()(w_path), pp_dy.derivative()(w_path)
    kappa = (dx_path * ddy_path - dy_path * ddx_path) / (dx_path**2 + dy_path**2) ** 1.5
    return HermitePath(
        w_path,
        pp_x(w_path),
        pp_y(w_path),
        dx_path,
        dy_path,
        np.arctan2(dy_path, dx_path),
        pp_x,
        pp_y,
        N_forward,
        kappa,
    )


class ALOSpsiHermite:
    """Adaptive LOS guidance along a sampled Hermite path.

    Create a new object to reset the estimate (MATLAB's ``clear``).
    """

    def __init__(self) -> None:
        self.beta_hat = 0.0

    def __call__(
        self,
        w_path: ArrayLike,
        x_path: ArrayLike,
        y_path: ArrayLike,
        dx_path: ArrayLike,
        dy_path: ArrayLike,
        pi_h: ArrayLike,
        x: float,
        y: float,
        h: float,
        Delta_h: float,
        pp_x: PiecewisePolynomial,
        pp_y: PiecewisePolynomial,
        idx_start: int,
        N_horizon: int,
        gamma_h: float | None = None,
    ) -> tuple[float, int, float]:
        """Return ``(LOSangle, idx_start, y_e)``; adaptive if ``gamma_h`` is given."""
        w_horizon = np.asarray(w_path)[idx_start : idx_start + N_horizon + 1]
        distances = np.hypot(pp_x(w_horizon) - x, pp_y(w_horizon) - y)
        idx_start = int(idx_start + np.argmin(distances))

        dx, dy = dx_path[idx_start], dy_path[idx_start]
        cross = dx * (y - y_path[idx_start]) - dy * (x - x_path[idx_start])
        y_e = cross / np.hypot(dx, dy)
        LOSangle = pi_h[idx_start] - np.arctan(y_e / Delta_h)
        if gamma_h is not None:
            LOSangle -= self.beta_hat
            self.beta_hat += h * gamma_h * Delta_h * y_e / np.sqrt(Delta_h**2 + y_e**2)
        return float(LOSangle), idx_start, float(y_e)


class PathProjection(NamedTuple):
    k: int  # segment index
    mu: float  # position within the segment, 0 to 1
    s: float  # path parameter
    xp: float
    yp: float
    pi: float  # path tangent angle
    ex: float  # along-track error
    ey: float  # cross-track error
    dist2: float


def projectToPath(
    w_path: ArrayLike,
    x_path: ArrayLike,
    y_path: ArrayLike,
    x: float,
    y: float,
    pi_h: ArrayLike,
    k_old: int,
    dsFwd: float,
) -> PathProjection:
    """Project (x, y) onto the sampled path, searching near segment ``k_old``."""
    ps, px, py, ppi = (
        np.asarray(v, dtype=float).ravel() for v in (w_path, x_path, y_path, pi_h)
    )
    N = ps.size
    if N < 2:
        raise ValueError("Path must have at least two samples")
    k_old = max(0, min(k_old, N - 2))
    k_min = max(0, k_old - 1)
    ahead = np.flatnonzero(ps <= ps[k_old] + dsFwd)
    k_max = min(N - 2, max(int(ahead[-1]), k_old + 1) if ahead.size else k_old + 1)

    p = np.array([x, y], dtype=float)
    start = np.column_stack((px[k_min : k_max + 1], py[k_min : k_max + 1]))
    end = np.column_stack((px[k_min + 1 : k_max + 2], py[k_min + 1 : k_max + 2]))
    segments = end - start
    L2 = np.sum(segments**2, axis=1)
    along = np.sum((p - start) * segments, axis=1)
    degenerate = L2 < 1e-12
    mu = np.clip(
        np.divide(along, L2, out=np.zeros_like(along), where=~degenerate), 0, 1
    )
    projections = start + mu[:, None] * segments
    dist2 = np.sum((p - projections) ** 2, axis=1)
    dist2 = np.where(np.isnan(dist2), np.inf, dist2)

    i = int(np.argmin(dist2))  # the first of equally near segments
    if not np.isfinite(dist2[i]):
        values = (ps[k_old], px[k_old], py[k_old], ppi[k_old], 0.0, 0.0, np.inf)
        return PathProjection(k_old, 0.0, *(float(v) for v in values))
    k = k_min + i
    d = p - projections[i]
    angle = ppi[k] + mu[i] * ssa(ppi[k + 1] - ppi[k])
    c, s = np.cos(angle), np.sin(angle)
    values = (
        ps[k] + mu[i] * (ps[k + 1] - ps[k]),
        *projections[i],
        angle,
        c * d[0] + s * d[1],
        -s * d[0] + c * d[1],
        dist2[i],
    )
    return PathProjection(k, float(mu[i]), *(float(v) for v in values))


class HybridPath(NamedTuple):
    NumSubpaths: int
    Order: int
    a: list[Array]  # x-coefficients of each subpath, highest power first
    b: list[Array]  # y-coefficients
    A: Array  # constraint matrix of the linear system


def hybridPath(WP: ArrayLike, r: int, lambda_: float) -> HybridPath:
    """Hybrid path of order 2r+1 through the (N+1, 2) waypoint array ``WP``."""
    WP = np.asarray(WP, dtype=float)
    order = 2 * r + 1
    N = WP.shape[0] - 1

    A = np.zeros((order + 1, order + 1))
    coefs = np.ones(order + 1)
    A[0, order] = 1
    A[1, :] = coefs
    derivative = coefs
    for k in range(2, r + 2):
        derivative = np.polyder(derivative)
        coefs = np.concatenate((derivative, np.zeros(k - 1)))
        A[2 * k - 2, order + 1 - k] = derivative[-1]
        A[2 * k - 1, :] = coefs

    a, b = [], []
    for j in range(N):
        boundary = np.zeros((order + 1, 2))
        boundary[0] = WP[j]
        boundary[1] = WP[j + 1]
        if order > 2:  # first derivatives at both ends
            if j == 0:
                boundary[2] = WP[j + 1] - WP[j]
                boundary[3] = lambda_ * (WP[j + 2] - WP[j])
            elif j == N - 1:
                boundary[2] = lambda_ * (WP[j + 1] - WP[j - 1])
                boundary[3] = WP[j + 1] - WP[j]
            else:
                boundary[2] = lambda_ * (WP[j + 1] - WP[j - 1])
                boundary[3] = lambda_ * (WP[j + 2] - WP[j])
        solution = np.linalg.solve(A, boundary)
        a.append(solution[:, 0])
        b.append(solution[:, 1])
    return HybridPath(N, order, a, b, A)


def getPathSignals(path: HybridPath, s: float) -> tuple[Array, list[Array]]:
    """Return ``(pd, pd_der)``: position and derivatives at path parameter ``s``."""
    if s < 0:
        s = 0.0
    elif s >= path.NumSubpaths:
        s = path.NumSubpaths - 1e3 * np.finfo(float).eps
    i = int(np.floor(s))
    t = s - i
    a, b = path.a[i], path.b[i]
    pd = np.array([np.polyval(a, t), np.polyval(b, t)])
    pd_der = []
    for _ in range(path.Order):
        a, b = np.polyder(a), np.polyder(b)
        pd_der.append(np.array([np.polyval(a, t), np.polyval(b, t)]))
    return pd, pd_der


def _with_midpoint(x_vector: ArrayLike, y_vector: ArrayLike) -> tuple[Array, Array]:
    x = np.asarray(x_vector, dtype=float).ravel()
    y = np.asarray(y_vector, dtype=float).ravel()
    if x.size != y.size:
        raise ValueError("The number of X and Y coordinates must be the same")
    if x.size < 2:
        raise ValueError("You must provide more than one waypoint")
    if x.size == 2:
        x = np.array([x[0], x.mean(), x[1]])
        y = np.array([y[0], y.mean(), y[1]])
    return x, y


def _path_length(a: Array, b: Array, intervals: Sequence[tuple[float, float]]) -> float:
    length = 0.0
    for (start, end), ax, ay in zip(intervals, a, b, strict=True):
        th = np.linspace(start, end, 100)
        length += np.hypot(
            np.diff(np.polyval(ax, th)), np.diff(np.polyval(ay, th))
        ).sum()
    return float(length)


def _path_table(a: Array, b: Array) -> Array:
    """Stack the coefficients of the path and of its first three derivatives.

    As upstream, each derivative is padded with leading zeros to the same width.
    """
    width = a.shape[1]
    blocks = [a, b]
    for order in (1, 2, 3):
        for c in (a, b):
            rows = np.zeros_like(c)
            for i, row in enumerate(c):
                derivative = np.polyder(row, order)
                rows[i, width - derivative.size :] = derivative
            blocks.append(rows)
    return np.hstack(blocks).T


def order3(
    x_vector: ArrayLike,
    y_vector: ArrayLike,
    mode: int,
    xstart: float,
    xfinal: float,
    ystart: float,
    yfinal: float,
) -> tuple[Array, float]:
    """Cubic spline path. Return ``(table, pathlength)``.

    The end conditions are velocities when ``mode`` is 1, else accelerations.
    Unlike upstream there is no ``drawmode`` argument.
    """
    x, y = _with_midpoint(x_vector, y_vector)
    N = x.size - 1

    def position(t: float) -> list[float]:
        return [t**3, t**2, t, 1]

    def velocity(t: float) -> list[float]:
        return [3 * t**2, 2 * t, 1, 0]

    def acceleration(t: float) -> list[float]:
        return [6 * t, 2, 0, 0]

    end_condition = velocity if mode == 1 else acceleration
    A = np.zeros((4 * N, 4 * N))
    rhs = np.zeros((4 * N, 2))
    A[0, :4] = end_condition(0)
    A[1, :4] = position(0)
    A[-2, -4:] = position(N)
    A[-1, -4:] = end_condition(N)
    rhs[0] = xstart, ystart
    rhs[1] = x[0], y[0]
    rhs[-2] = x[N], y[N]
    rhs[-1] = xfinal, yfinal
    for i in range(1, N):  # continuity at the inner waypoints
        row, col = 4 * i - 2, 4 * i
        A[row, col - 4 : col] = position(i)
        A[row + 1, col : col + 4] = position(i)
        A[row + 2, col - 4 : col] = np.negative(velocity(i))
        A[row + 2, col : col + 4] = velocity(i)
        A[row + 3, col - 4 : col] = np.negative(acceleration(i))
        A[row + 3, col : col + 4] = acceleration(i)
        rhs[row] = rhs[row + 1] = x[i], y[i]

    solution = np.linalg.solve(A, rhs)
    a = solution[:, 0].reshape(N, 4)
    b = solution[:, 1].reshape(N, 4)
    length = _path_length(a, b, [(i, i + 1) for i in range(N)])

    return _path_table(a, b), length


def order5(
    constraint: bool, x_vector: ArrayLike, y_vector: ArrayLike
) -> tuple[Array, float]:
    """Fifth-order spline path. Return ``(table, pathlength)``.

    ``constraint`` limits the slope changes between legs. Unlike upstream there
    is no ``drawmode`` argument.
    """
    x, y = _with_midpoint(x_vector, y_vector)
    N = x.size - 1
    dx = np.append(np.diff(x), 0.0)
    dy = np.append(np.diff(y), 0.0)
    if constraint:
        for d in (dx, dy):
            for i in range(N):
                if abs(d[i + 1]) >= abs(3 * d[i]) and d[i] != 0:
                    d[i + 1] = np.sign(d[i + 1]) * 3 * abs(d[i])

    # position, velocity and acceleration at th = 0 and th = 1
    A = np.array(
        [
            [0, 0, 0, 0, 0, 1],
            [1, 1, 1, 1, 1, 1],
            [0, 0, 0, 0, 1, 0],
            [5, 4, 3, 2, 1, 0],
            [0, 0, 0, 2, 0, 0],
            [20, 12, 6, 2, 0, 0],
        ],
        dtype=float,
    )

    def coefficients(p: Array, d: Array) -> Array:
        rhs = np.array([p[:-1], p[1:], d[:-1], d[1:], np.zeros(N), np.zeros(N)])
        return np.linalg.solve(A, rhs).T

    a = coefficients(x, dx)
    b = coefficients(y, dy)
    return _path_table(a, b), _path_length(a, b, [(0, 1)] * N)
