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
    """Cubic Hermite path through the waypoints, sampled for speed ``Umax``.

    MATLAB documentation
    --------------------
    From ``GNC/hermiteSpline.m``:

    hermiteSpline computes paths and path tangents using Hermite spline
    interpolation with chord-length parameterization. Interior tangents bisect
    the incoming and outgoing segment directions, giving a shared nonzero
    derivative through corners, including axis-aligned right-angle turns.
    Endpoint tangents follow the first and last segments. Consecutive duplicate
    waypoints and exact direction reversals are not supported.
    The function calculates a path through the waypoints, estimating the
    number of intervals (moving horizon) needed
    to find the crosstrack error for a vehicle moving at speed Umax. It
    provides the path variables, the x and y coordinates along the path,
    their derivatives, and the angle of the path tangent relative to North.

    Inputs:
      wpt    - A struct containing fields `pos.x` and `pos.y` that are vectors
               of x and y coordinates of waypoints.
      Umax   - Maximum speed along the path (m/s).
      h      - Sampling interval for calculating path intervals (s).

    Outputs:
      w_path  - A vector of path parameter values.
      x_path  - X coordinates evaluated along the path (North).
      y_path  - Y coordinates evaluated along the path (East).
      dx_path - Derivatives of x coordinates along the path.
      dy_path - Derivatives of y coordinates along the path.
      pi_h    - Path tangent angles along the path relative to North (radians).
      pp_x    - Piecewise polynomial for x coordinates.
      pp_y    - Piecewise polynomial for y coordinates.
      N_forward - Number of intervals corresponding to a horizon of 1 second,
                  calculated based on maximum speed and path interval length.
      kappa   - Curvature along the path.

    Example:
      wpt.pos.x = [0, 100, 200];
      wpt.pos.y = [0, 50, 100];
      [w_path, x_path, y_path, dx_path, dy_path, pi_h, pp_x, pp_y, N_forward] =
          hermiteSpline(wpt, 5, 0.1);

    Original author: Thor I. Fossen
    Date:      2024-04-21
    Revisions:
      2024-06-22 Replaced pchip with makima.
      2026-10-18 Replaced coordinate-wise MAKIMA with shared Hermite tangents.
    """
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

    MATLAB documentation
    --------------------
    From ``GNC/ALOSpsiHermite.m``:

    ALOSpsiHermite computes the line-of-sight (LOS) angle for path
    following in a cubic Hermite spline path through a 2xn table of waypoints.
    This function determines the desired course angle (chi_ref) or yaw angle
    (psi_ref) using LOS guidance law.

    When gamma_h is omitted as a function argument, the desired course angle,
    chi_ref, is returned. If gamma_h is provided, the desired yaw angle,
    psi_ref,is computed based on adaptive LOS guidance.

    Usage:
      [chi_d, idx_start, y_e] = ALOSpsiHermite(w_path, x_path, y_path,
         dx_path, dy_path, pi_h, x, y, h, Delta_h, pp_x, pp_y, idx_start,
         N_horizon)

      [psi_d, idx_start, y_e] = ALOSpsiHermite(w_path, x_path, y_path,
         dx_path, dy_path, pi_h, x, y, h, Delta_h, pp_x, pp_y, idx_start,
         N_horizon, gamma_h)

    Inputs:
      w_path, x_path, y_path - Waypoints and their corresponding Hermite
                               spline coordinates on the path.
      dx_path, dy_path       - Derivatives of the x and y coordinates.
      pi_h                   - Path-tangential angle with respect to
                               North (rad).
      x, y                   - Current vehicle position coordinates (m).
      h                      - Sampling time (s).
      Delta_h                - Look-ahead distance (m).
      pp_x, pp_y             - Piecewise polynomial structures for x and y
                               coordinates.
      idx_start              - Starting index for the moving horizon.
      N_horizon              - Number of intervals within the horizon
                               (typically 1s).
      gamma_h (optional)     - Positive adaptive gain constant for yaw angle
                               adjustment.

    Outputs:
      LOSangle               - Desired course angle chi_d or yaw angle
                               psi_d (rad).
      idx_start              - Updated start index of the moving horizon.
      y_e                    - Cross-track error expressed in the path-
                               tangential frame (m).

    The function utilizes LOS and ALOS guidance laws:
      chi_ref[k] = pi_h - atan(y_e[k] / Delta_h)
      psi_ref[k] = pi_h - beta_hat[k] - atan(y_e[k] / Delta_h)
      beta_hat[k+1] = beta_hat[k] + h * gamma_h * Delta_h * ...
                      y_e[k] / sqrt(Delta_h^2 + y_e[k]^2)

    Examples of use include autonomous vehicle path following and dynamic
    positioning systems in marine and aerial vehicles.

    References:
      T. I Fossen (2023). An Adaptive Line-of-Sight (ALOS) Guidance Law
      for Path Following of Aircraft and Marine Craft. IEEE Transactions on
      Control Systems Technology 31(6),2887-2894.
      https://doi.org/10.1109/TCST.2023.3259819

    Original author: Thor I. Fossen
    Date:      2024-04-21
    Revisions:
      2026-11-06: y_e is the perpendicular distance to the path tangent at the
                  nearest sample, not the distance to the nearest sample.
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
    """Project (x, y) onto the sampled path, searching near segment ``k_old``.

    MATLAB documentation
    --------------------
    From ``GNC/projectToPath.m``:

    projectToPath computes the orthogonal projection of a vehicle position
    onto a sampled 2-D path. The path is represented by discrete North-East
    coordinates and the corresponding path tangent angle at each sample.

    The search is local: only the current segment index k_old and a limited
    number of forward samples dsFwd are searched. This prevents the
    projection from jumping to a distant part of the path when the path
    crosses itself or loops.

    Inputs:
      w_path   : Path parameter vector (e.g. sample index or arc-length-like
                 parameter) corresponding to x_path and y_path.

      x_path   : North coordinates of the sampled path points.

      y_path   : East coordinates of the sampled path points.

      x, y     : Vehicle position in North-East coordinates:
                     x = North position (m)
                     y = East position  (m)

      pi_h     : Path tangent angle at each sampled path point (rad),
                 measured relative to North:
                     pi_h = atan2(dy_path, dx_path)

      k_old    : Previous projection segment index. The search starts near
                 this segment to ensure continuity of the projection.

      dsFwd    : Number of forward path samples to search when computing the
                 minimum cross-track distance.

    Output:
      proj     : Struct containing the local path projection information:

         proj.k
              Segment index k such that the projection lies on the segment
              between samples k and k+1.

         proj.mu
              Local interpolation parameter on the segment:
                  mu = 0   -> projection at sample k
                  mu = 1   -> projection at sample k+1

         proj.s
              Interpolated path parameter at the projected point.

         proj.xp, proj.yp
              North-East coordinates of the projected point on the path (m).

         proj.pi
              Path tangent angle at the projected point (rad).

         proj.ex
              Along-track error (m), positive in the path tangent direction.

         proj.ey
              Signed cross-track error (m), positive to the left of the path
              tangent direction.

         proj.dist2
              Squared Euclidean distance from the vehicle position to the
              projected point:

                  dist2 = ex^2 + ey^2

    Example:
      proj = projectToPath(w_path, x_path, y_path, xN, yE, pi_h, k_old, 200);

    Original author: Thor I. Fossen
    Date:      2026-03-30
    """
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
    """Hybrid path of order 2r+1 through the (N+1, 2) waypoint array ``WP``.

    MATLAB documentation
    --------------------
    From ``GNC/hybridPath.m``:

    path = hybridPath(WP,r,lambda,PlotFlag)

    Function that generates the coefficients for subpaths between given waypoints.
    Each subpath is parametrized by t in [0,1), and smoothly connected at the waypoints.
    This
    then correspond to a hybrid parametrized path, where Index i identifies the subpath,
    and
    the parameter t in [0,1) identifies the location along the subpath. The path and its
    derivatives up to r = (Order-1)/2 are guaranteed to be continuous at the waypoints.

    Input data:
       WP         - A matrix of waypoints, with the x-coordinates in the 1st column
                    and y-coordinates in the 2nd column.
       r          - Order of derivatives with continuity at the waypoints.
       lambda     - Constant that tunes the curvature at the intermediate waypoints.
       PlotHandle - Figure number for plotting the path; Empty: No plot.

    Output data:
       path       - A Matlab data structure with the following fields:
                   .NumSubpaths: Number of subpaths.
                   .Order: Order of polynomials (=2*ord+1).
                   .WP: x- and y-coordinates of waypoints.
                   .LinSys: Liner set of equations Ax=b to solve the subpaths:
                      .A:     Common A matrix for both x- and y-coefficients.
                      .bx:    Cell structure that contains the b-vector for each subpath
                      for the x-coordinates.
                      .by:    Cell structure that contains the b-vector for each subpath
                      for the y-coordinates.
                   .coeff: Coefficients for the subpaths:
                      .a:     Cell structure that contains the a-coefficients for the
                      x-coordinates.
                      .b:     Cell structure that contains the b-coefficients for the
                      y-coordinates.
                      .a_der: Cell structure that contains the a-coefficients for the
                      derivatives
                              for the x-coordinates of the path up to the polynomial
                              order.
                      .b_der: Cell structure that contains the b-coefficients for the
                      derivatives
                              for the y-coordinates of the path up to the polynomial
                              order.

       Original author: Roger Skjetne
       Date created:  2014-02-10  Roger Skjetne.
       Revised:
    """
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
    """Return ``(pd, pd_der)``: position and derivatives at path parameter ``s``.

    MATLAB documentation
    --------------------
    From ``GNC/getPathSignals.m``:

    pathSignals = getPathSignals(path,s) generates the coefficients for
    subpaths between given waypoints. Each subpath is parametrized by t in
    [0,1), and smoothly connected at the waypoints. This corresponds to a
    hybrid parametrized path, where Index i identifies the subpath, and the
    parameter t in [0,1)identifies the location along the subpath.

    Input data:
     path         - A Matlab data structure with the following fields:
                   .NumSubpaths: Number of subpaths.
                   .Order: Order of polynomials.
                   .WP: x- and y-coordinates of waypoints.
                   .LinSys: Liner set of equations Ax=b to solve the subpaths:
                      .A:     Common A matrix for both x- and y-coefficients.
                      .bx:    Cell structure that contains the b-vector for
                              each subpath for the x-coordinates.
                      .by:    Cell structure that contains the b-vector for
                              each subpath for the y-coordinates.
                   .coeff: Coefficients for the subpaths:
                      .a:     Cell structure that contains the a-coefficients
                              for the x-coordinates.
                      .b:     Cell structure that contains the b-coefficients
                              for the y-coordinates.
                      .a_der: Cell structure that contains the a-coefficients
                              for the derivatives
                              for the x-coordinates of the path.
                      .b_der: Cell structure that contains the b-coefficients
                              for the derivatives for the y-coordinates of
                              the path.
                  - Scalar path variable in interval [0,N).

    Output data:
     pathSignals  - A Matlab data structure with the following fields:
                   .pd:     Location (xd,yd) along the path corresponding to
                            the value s.
                   .pd_der: Value of path derivatives at (xd,yd)
                            corresponding to s. This contains a cell for each
                            derivative vector up to the polynomial order of
                            the path basis functions, i.e.,
                            pathSignals.pd_der{1} contains 1st derivatives,
                            pathSignals.pd_der{2} the 2nd derivatives, and so on.
                            Note that the path derivatives are guaranteed to
                            be continuous at the waypoints only for
                            derivatives up to r = (Order-1)/2.

       Original author: Roger Skjetne
       Date created:  2014-02-10  Roger Skjetne
       Revised:
    """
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

    MATLAB documentation
    --------------------
    From ``GNC/order3.m``:

    [table, pathlength] = ORDER3(x_vector,y_vector, drawmode, mode, xstart, xfinal,
    ystart, yfinal)

    Path generation using cubic polynomials.

    This version uses the cubic spline method to create a third-order polynomial going
    through
    all the waypoints. All calculations are made offline, and the coefficients are
    returned in
    table-form. The variable is theta, and it is increased with one between each
    waypoint.

    Usage:
    [table, pathlength] = order3([0 200 400 700 1000],[0 600 500 400 1200],1,1,0,0,0,0)

    Original author: Jørgen Corneliussen
    Date:     20 November 2002
    Revisions: 2026-11-02 : The waypoint inserted for two waypoints is the midpoint
               (x1+x2)/2 and (y1+y2)/2; it was the half difference (x2-x1)/2, which is
               the midpoint only when the first waypoint is the origin.
               2026-11-06 : Solve A*x = y with the backslash operator. In an
               80-piece test, the maximum knot error decreased from 4.4e-5 m
               to 3e-9 m.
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

    MATLAB documentation
    --------------------
    From ``GNC/order5.m``:

    [table, pathlength] = ORDER5(drawmode, constraint, x_vector,y_vector)
    Path generation using 5th order polynomials.

    This version uses a fifth-order polynomial and makes the second
    derivatives in each waypoint start and end in zero. The calculations are
    done offline, and the coefficients are returned in table-form.

    Usage:
    [table, pathlength] = order5(1, 0, [0 200 400 700 1000],[0 600 500 400 1200])

    Original author: Jørgen Corneliussen
    Date:         20 Nov 2002
    Revisions: 2026-11-02 : The waypoint inserted for two waypoints is the midpoint
               (x1+x2)/2 and (y1+y2)/2; it was the half difference (x2-x1)/2, which is
               the midpoint only when the first waypoint is the origin.
               2026-11-06 : The constraint limits the size of a derivative and keeps
               its sign; it replaced the derivative by +3 times the previous one,
               which reversed the direction at a waypoint where the path turns back.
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
