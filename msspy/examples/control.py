"""Control examples: feedback, LQ, sliding mode and reference models."""

from collections.abc import Mapping
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.linalg import solve_continuous_are
from scipy.optimize import least_squares
from scipy.signal import cont2discrete

from .._simulation import RandomSource, records, time_vector
from ..craft.ship import mariner, zeefakkel
from ..gnc.control import lqtracker
from ..gnc.utils import sat
from ..library.constants import mssConstants
from ..library.kinematics import ssa
from ..library.numerical_methods import euler2
from ..library.plotting import BLACK, BLUE, RED, Figure, figures, legend, panel

Array = NDArray[np.float64]


def _generator(rng: RandomSource | None) -> RandomSource:
    return np.random.default_rng(1) if rng is None else rng


def exFeedback(
    N: int = 500, r: float = 0.5, *, rng: RandomSource | None = None
) -> dict:
    """State feedback with a feedforward gain.

    Fields: ``time``, ``x``, ``u`` and the reference ``r``.

    MATLAB documentation
    --------------------
    From ``mssExamples/exFeedback.m``:

    This script simulates numerical integration of a 1st-order system with
    feedback and feedforward control laws. Euler's method is implemented
    using a for-end loop, and the results are stored in a table and plotted.

    Continuous-time system:    .
                               x = a * x + b * u + w
    Control law:
                               u = -k * x + kr * r

    Definitions:               w = white noise
                               u = control input
                               x = state
                               r = reference signal

    Original author: 2018-10-21 Thor I. Fossen
    """
    rng = _generator(rng)
    h, a, b, k = 0.1, -0.1, 1.0, 0.1
    kr = -(a - b * k) / b  # steady-state feedforward gain
    x = -0.1
    data = records(h * np.arange(N + 1), x=1, u=1)
    for i in range(N + 1):
        u = -k * x + kr * r
        w = 0.02 * rng.standard_normal()
        data["x"][i], data["u"][i] = x, u
        x += h * (a * x + b * u + w)
    data["r"] = r
    return data


def exIntWindup(
    T_final: float = 200, t_switch: float = 100, *, rng: RandomSource | None = None
) -> dict:
    """PI control with saturation, without and with anti-windup.

    Fields: ``time``, and state, integral state and input ``x1``, ``z1``, ``u1``
    without anti-windup and ``x2``, ``z2``, ``u2`` with it.

    MATLAB documentation
    --------------------
    From ``mssExamples/exIntWindup.m``:

    exIntWindup
    This script demonstrates integrator windup when the control law is
    saturated. The solution is to modify the integrator term using anti-windup.
    The control objective is to regulate x to constant reference x_ref using:

    Continuous-time system:
                   x_dot  = a * x + u + w
    Control law:
                   e = x - x_ref
                   u = - Kp * e - Ki * z_dot,    z_dot = e

    Definitions:   w: Disturbance
                   u: Control input
                   x: State
                   z: Integral state

    Original author: 2024-09-04 Thor I. Fossen
    """
    rng = _generator(rng)
    h, a, Kp, Ki = 0.1, -0.1, 1, 0.5
    u_max, u_min = 0.7, -0.7
    data = records(time_vector(T_final, h), x1=1, z1=1, u1=1, x2=1, z2=1, u2=1)
    for run, anti_windup in (("1", False), ("2", True)):
        x, z, x_ref = 0.0, 0.0, 5.0
        for i, t in enumerate(data["time"]):
            w = 0.01 * rng.standard_normal()
            if t > t_switch:
                x_ref = -2.0
            e = x - x_ref
            u_unsat = -Kp * e - Ki * z
            if not anti_windup:
                u = min(max(u_unsat, u_min), u_max)
                state = x, z, u
                z += h * e
            else:
                u = u_unsat
                z += h * e
                if u_unsat > u_max:
                    u = u_max
                    z -= (h / Ki) * (u - u_unsat)
                elif u < u_min:
                    u = u_min
                    z -= (h / Ki) * (u - u_unsat)
                state = x, z, u
            for name, value in zip(("x", "z", "u"), state, strict=True):
                data[name + run][i] = value
            x += h * (a * x + u + w)
    return data


def exLQFinHor(T: float = 10, Ts: float = 0.01) -> dict:
    """Finite-horizon LQ trajectory tracking of a mass-damper-spring.

    Fields: ``time``, the states ``x``, the reference ``x_ref``, the input ``u``,
    the Riccati elements ``p11``, ``p12``, ``p22`` and the feedforward ``h``.

    MATLAB documentation
    --------------------
    From ``mssExamples/exLQFinHor.m``:

    exLQFinHor requires the Matlab control systems toolbox
    LQ finite time-horizon tracking of mass-damper-spring system

    Original author: Roger Skjetne
    Date:      28 January 2001
    Revisions:
      15 June 2001, T. I. Fossen - minor changes of notation
      9 June 2020, T. I. Fossen - removed disturbance FF
    """
    N = round(T / Ts)
    A = np.array([[0, 1], [-1, -2]])
    B = np.array([[0], [1]])
    E = np.zeros((2, 1))
    C = np.array([[1, 0]])
    Ad, Bd, *_ = cont2discrete((A, np.hstack((B, E)), C, np.zeros((1, 2))), Ts, "foh")
    Umax = 20
    Ar = np.array([[0, 1], [-1, -1]])
    Ar_d, Br_d, *_ = cont2discrete((Ar, B, C, np.zeros((1, 1))), Ts, "foh")
    Qt = 1000 * C.T @ C
    R, Qf = 5, 0

    time = Ts * np.arange(N + 1)
    xr = np.zeros(2)
    Xref = np.zeros((N + 1, 2))
    for k in range(N + 1):
        Xref[k] = xr
        xr = Ar_d @ xr + Br_d[:, 0] * np.sin(k * Ts)

    P = Qf * C.T @ C
    h = -(C.T * Qf @ C) @ np.zeros(2)
    H = np.zeros((N + 1, 2))
    Ps = np.zeros((N + 1, 2, 2))
    G = B @ B.T / R
    for k in range(N, -1, -1):  # backwards in time
        H[k], Ps[k] = h, P
        K = A - G @ P
        hdot = -K.T @ h + Qt @ Xref[k]
        Pdot = -P @ A - A.T @ P + P @ G @ P - Qt
        h = h - Ts * hdot
        P = P - Ts * Pdot

    x = np.array([1.0, 2.0])
    X, u = np.zeros((N + 1, 2)), np.zeros(N + 1)
    for k in range(N + 1):
        X[k] = x
        u[k] = np.clip(-(B[:, 0] @ (Ps[k] @ x + H[k])) / R, -Umax, Umax)
        x = Ad @ x + Bd @ np.array([u[k], np.cos(k * Ts)])
    return {
        "time": time,
        "x": X,
        "x_ref": Xref,
        "u": u,
        "p11": Ps[:, 0, 0],
        "p12": Ps[:, 1, 0],
        "p22": Ps[:, 1, 1],
        "h": H,
    }


def exLQR(Q: ArrayLike = 1, R: ArrayLike = 1) -> dict:
    """LQ regulator of a mass-damper-spring.

    Fields: the feedback gain ``G``, the Riccati solution ``P`` and the closed
    loop eigenvalues ``E``.

    MATLAB documentation
    --------------------
    From ``mssExamples/exLQR.m``:

    The script computes the LQR gains for a mass-damper system.

    Original author: Thor I. Fossen
    Date:      2001-06-25
    Revisions:
    """
    A = np.array([[0, 1], [-1, -2]])
    B = np.array([[0], [1]])
    C = np.array([[1, 0]])
    Q, R = np.atleast_2d(Q), np.atleast_2d(R)
    P = solve_continuous_are(A, B, C.T @ Q @ C, R)
    K = np.linalg.solve(R, B.T @ P)
    return {"G": -K, "P": P, "E": np.sort_complex(np.linalg.eigvals(A - B @ K))}


def exLQtrack(Q: ArrayLike = 1, R: ArrayLike = 1) -> dict:
    """LQ tracker gains of a mass-damper-spring. Fields: ``G1``, ``G2``.

    MATLAB documentation
    --------------------
    From ``mssExamples/exLQtrack.m``:

    The script computes the LQ optimal tracking gains for a mass-damper
    system.

    Original author: Thor I. Fossen
    Date:      2001-06-25
    Revisions:
    """
    G1, G2 = lqtracker([[0, 1], [-1, -2]], [0, 1], [[1, 0]], Q, R)
    return {"G1": G1, "G2": G2}


def exObsCtr() -> dict:
    """Controllability and observability of a 76.2 m Northern Clipper model.

    Fields: ``M``, ``D``, the matrices ``A``, ``B`` of the model, ``F``, ``H`` of
    the model with a bias, and the ranks ``n_ctrb``, ``n_obsv`` and
    ``n_ctrb_integral`` (with integral states).

    MATLAB documentation
    --------------------
    From ``mssExamples/exObsCtr.m``:

    The script computes observability and controllability matrices for
    the 76.2 m Northern Clipper example. It uses the nondimensional
    coefficients documented in northernClipper.m with its own scaling.

    Original author: Thor I. Fossen
    Date:      11 July 2002
    Revisions:
      20 Dec 2009   - Minor modifications
    """
    L, m = 76.2, 6000e3
    g = mssConstants().g
    T = np.diag([1, 1, L])
    Tinv = np.diag([1, 1, 1 / L])
    Mbis = np.array([[1.1274, 0, 0], [0, 1.8902, -0.0744], [0, -0.0744, 0.1278]])
    Dbis = np.array([[0.0358, 0, 0], [0, 0.1183, -0.0124], [0, -0.0041, 0.0308]])
    Athr = np.diag([-1 / 100] * 3)
    M = m * Tinv @ Tinv @ (T @ Mbis @ Tinv)
    D = m * np.sqrt(g / L) * Tinv @ Tinv @ (T @ Dbis @ Tinv)

    Z, I = np.zeros((3, 3)), np.eye(3)
    Minv = np.linalg.inv(M)
    A = np.block([[Z, I, Z], [Z, -Minv @ D, Minv], [Z, Z, Athr]])
    B = np.vstack((Z, Z, -Athr))
    F = np.block([[Z, Z, I], [Z, Z, Z], [Z, Minv, -Minv @ D]])
    H = np.hstack((I, Z, Z))
    C = np.hstack((I, Z, Z))
    Aa = np.block([[Z, C], [np.zeros((9, 3)), A]])
    Ba = np.vstack((Z, B))

    def ctrb(A: Array, B: Array) -> Array:
        blocks = [B]
        for _ in range(A.shape[0] - 1):
            blocks.append(A @ blocks[-1])
        return np.hstack(blocks)

    def rank(X: Array) -> int:
        return int(np.linalg.matrix_rank(X))

    return {
        "M": M,
        "D": D,
        "A": A,
        "B": B,
        "F": F,
        "H": H,
        "n_ctrb": rank(ctrb(A, B)),
        "n_obsv": rank(ctrb(F.T, H.T).T),
        "n_ctrb_integral": rank(ctrb(Aa, Ba)),
    }


def exQuadProg(Umax: float = 10) -> dict:
    """Cubic path between two waypoints with the shortest time within ``Umax``.

    Fields: the final time ``t1``, the polynomial coefficients ``Acoeff`` and
    ``Bcoeff`` of x(t) and y(t), ``t``, ``x``, ``y``, ``U`` along the path, and the
    waypoints ``x_wp``, ``y_wp``.

    MATLAB documentation
    --------------------
    From ``mssExamples/exQuadProg.m``:

    Quadratic programming for waypoint trajectory generation. Two cubic
    polynomials are fitted to two waypoints where the speed and position
    are specified. The starting time is t0 while the arrival time t1 at
    next waypoint is unknown.

    Cubic spline between two points:
      x(t) = a3*t^3 + a2*t^2 + a1*t + a0
      y(t) = b3*t^3 + b2*t^2 + b1*t + b0

    Original author: Thor I. Fossen
    Date:      9 July 2002
    Revisions:
    """
    t0, x0, y0, U0 = 0, 10, 10, 0
    x1, y1, U1 = 200, 100, 5
    psi0 = psi1 = np.arctan2(y1 - y0, x1 - x0)
    b = np.array(
        [x0, x1, y0, y1, U0 * np.cos(psi0), U0 * np.sin(psi0),
         U1 * np.cos(psi1), U1 * np.sin(psi1)]
    )  # fmt: skip
    for dt in range(1, 101):
        t1 = t0 + dt
        A = np.zeros((8, 8))
        for row, (t, offset) in enumerate(((t0, 0), (t1, 0), (t0, 4), (t1, 4))):
            A[row, offset : offset + 4] = t**3, t**2, t, 1
        for row, (t, offset) in enumerate(((t0, 0), (t0, 4), (t1, 0), (t1, 4)), 4):
            A[row, offset : offset + 3] = 3 * t**2, 2 * t, 1
        # The least-squares problem that upstream gives to quadprog, solved
        # directly as A is square.
        coefficients = np.linalg.solve(A, b)
        t = np.linspace(t0, t1, 101)
        Acoeff, Bcoeff = coefficients[:4], coefficients[4:]
        U = np.hypot(
            np.polyval(np.polyder(Acoeff), t), np.polyval(np.polyder(Bcoeff), t)
        )
        if U.max() < Umax:
            break
    else:
        raise ValueError("no final time up to 100 s keeps the speed below Umax")
    return {
        "t1": t1,
        "Acoeff": Acoeff,
        "Bcoeff": Bcoeff,
        "t": t,
        "x": np.polyval(Acoeff, t),
        "y": np.polyval(Bcoeff, t),
        "U": U,
        "x_wp": np.array([x0, x1]),
        "y_wp": np.array([y0, y1]),
    }


def exRefMod(T_final: float = 20, r: float = 10) -> dict:
    """Second-order reference models of a position step ``r``.

    Fields: ``time`` and ``[position, velocity]`` for linear damping ``y1``,
    quadratic damping ``y2`` and velocity saturation ``y3``; also ``delta`` (the
    quadratic damping) and ``v_max``.

    MATLAB documentation
    --------------------
    From ``mssExamples/exRefMod.m``:

    exRefMod   Second-order reference model with nonlinear damping and velocity
               saturation.

    Original author: Thor I. Fossen
    Date:      2001-11-03
    Revisions:
    """
    zeta, w, delta, v_max, h = 1, 1, 1, 1, 0.1
    data = records(time_vector(T_final, h), y1=2, y2=2, y3=2)
    for name in ("y1", "y2", "y3"):
        x, v = 0.0, 0.0
        for i in range(data["time"].size):
            data[name][i] = x, v
            x_dot = v
            v_dot = w**2 * (r - x) - 2 * zeta * w * v
            if name == "y2":
                v_dot -= delta * abs(v) * v
            v += h * v_dot
            if name == "y3":
                v = float(sat(v, v_max))
            x += h * x_dot
    data.update(delta=delta, v_max=v_max)
    return data


def _reference_model(wn: float) -> tuple[Array, Array]:
    Ad = np.array([[0, 1, 0], [0, 0, 1], [-(wn**3), -3 * wn**2, -3 * wn]])
    return Ad, np.array([0, 0, wn**3])


def exSMC(flag: int = 3, N: int = 6000) -> dict:
    """Sliding mode heading control of ms Zeefakkel.

    ``flag`` selects sign(sigma) (1), tanh(sigma / phi) (2) or the saturation
    function (3). Fields: ``time``, ``psi``, ``r``, ``delta``, ``delta_c`` and
    the reference ``xd`` (angle, rate, acceleration).

    MATLAB documentation
    --------------------
    From ``mssExamples/exSMC.m``:

    Integral sliding mode control (SMC) design for heading autopilot.
    A conventional SMC is designed for the Norrbin (1963) nonlinear yaw model

                          psi_dot = r
          T r_dot + n3 r^3 + n1 r = K delta + d_r

    where d_r is an unknown bounded disturbance in yaw and

      [psi_dot, r_dot, delta_dot] = zeefakkel(r,U,delta,delta_c,d_r)

    is the Norrbin model for the Zeefakkel (Length 45 m), including
    actuator dynamics and saturation.

    Original author: Thor I. Fossen
    Date:      19 June 20200
    Revisions: 30 Aug 2023 - minor updates and improvements
               13 Nov 2026 - Corrected switching-law selection for flag 2.
    """
    if flag not in (1, 2, 3):
        raise ValueError("flag must be 1, 2 or 3")
    h = 0.05
    psi_ref = np.deg2rad(10)
    T_hat, K_hat, n3, n1 = 30, 0.3, 0.4, 1
    K_sigma, phi, lam = 0.1, 0.001, 0.1
    z_psi = psi = r = delta = 0.0
    U = 4
    d_r = 0.37 * np.deg2rad(1)
    Ad, Bd = _reference_model(0.1)
    xd = np.zeros(3)

    data = records(h * np.arange(N + 1), psi=1, r=1, delta=1, delta_c=1, xd=3)
    for i, t in enumerate(data["time"]):
        if t > 100:
            psi_ref = np.deg2rad(-10)
        if t > 200:
            psi_ref = np.deg2rad(20)
        xd_dot = Ad @ xd + Bd * psi_ref

        e_psi = ssa(psi - xd[0])
        e_r = r - xd[1]
        sigma = e_r + 2 * lam * e_psi + lam**2 * z_psi
        r_r = r - sigma
        r_r_dot = xd[2] - 2 * lam * e_r - lam**2 * e_psi
        if flag == 1:
            switching = np.sign(sigma)
        elif flag == 2:
            switching = np.tanh(sigma / phi)
        else:
            switching = float(sat(sigma / phi, 1))
        delta_c = (1 / K_hat) * (
            T_hat * r_r_dot + (n3 * r**2 + n1) * r_r - K_sigma * switching
        )

        psi_dot, r_dot, delta_dot = zeefakkel(r, U, delta, delta_c, d_r)
        data["psi"][i], data["r"][i], data["delta"][i] = psi, r, delta
        data["delta_c"][i], data["xd"][i] = delta_c, xd

        xd = xd + h * xd_dot
        psi += h * psi_dot
        r += h * r_dot
        delta += h * delta_dot
        z_psi += h * e_psi
    return data


def exSTA(N: int = 40000) -> dict:
    """Adaptive-gain super-twisting heading control of ms Zeefakkel.

    Fields: ``time``, ``psi``, ``r``, ``delta``, ``delta_c``, the reference
    ``xd`` and the gains and state ``alpha``, ``beta``, ``v``.

    MATLAB documentation
    --------------------
    From ``mssExamples/exSTA.m``:

    Super twisting adaptive-gain (STA) sliding mode control for heading
    control. The yaw dynamics is based on the Norrbin (1963) nonlinear model

                          psi_dot = r
          T r_dot + n3 r^3 + n1 r = K delta + d_r

    where d_r is an unknown bounded disturbance in yaw and

      [psi_dot, r_dot, delta_dot] = zeefakkel(r,U,delta,delta_c,d_r)

    is the Norrbin model for the Zeefakkel (Length 45 m), including
    actuator dynamics and saturation.

    Original author: Thor I. Fossen
    Date:      20 June 2020
    Revisions: 29 Nov 2022 - Beta is changed to beta = beta_1 * alpha + beta_0
               30 Aug 2023 - Minor updates and improvements
               13 Nov 2026 - Added a boundary layer to both STA terms to reduce
               chattering.
    """
    h = 0.01
    psi_ref = np.deg2rad(10)
    T, K, lam = 30, 0.3, 0.05
    alpha_0, beta_0, beta_1 = 0.01, 0.00001, 0.0001
    phi = 2e-5
    v = alpha = psi = r = delta = 0.0
    U = 4
    d_r = K * np.deg2rad(1)
    Ad, Bd = _reference_model(0.1)
    xd = np.zeros(3)

    names = ("psi", "r", "delta", "delta_c", "alpha", "beta", "v")
    data = records(h * np.arange(N + 1), xd=3, **dict.fromkeys(names, 1))
    for i, t in enumerate(data["time"]):
        if t > 100:
            psi_ref, d_r = -10 * np.pi / 180, 2 * K * np.deg2rad(1)
        if t > 200:
            psi_ref, d_r = 10 * np.pi / 180, -2 * K * np.deg2rad(1)
        if t > 300:
            psi_ref, d_r = -10 * np.pi / 180, 0.0
        xd_dot = Ad @ xd + Bd * psi_ref

        e_psi = ssa(psi - xd[0])
        e_r = r - xd[1]
        sigma = e_r + lam * e_psi
        alpha_dot = 0 if abs(sigma) < 0.001 else alpha_0
        beta = beta_1 * alpha + beta_0
        s = float(sat(sigma / phi, 1))
        v_dot = -beta * s
        delta_c = (T / K) * (-alpha * np.sqrt(abs(sigma)) * s + v)

        psi_dot, r_dot, delta_dot = zeefakkel(r, U, delta, delta_c, d_r)
        values = (psi, r, delta, delta_c, alpha, beta, v)
        for name, value in zip(names, values, strict=True):
            data[name][i] = value
        data["xd"][i] = xd

        xd = xd + h * xd_dot
        psi += h * psi_dot
        r += h * r_dot
        delta += h * delta_dot
        v += h * v_dot
        alpha += h * alpha_dot
    return data


def exKT(N: int = 2000, delta_R: float = np.deg2rad(5)) -> dict:
    """Fit a first-order Nomoto model to a step response of the Mariner ship.

    Fields: ``time``, the yaw rate ``r``, the fitted rate ``r_fit``, the Nomoto
    gain ``K`` (1/s) and time constant ``T`` (s), and the rudder ``delta_R``.

    MATLAB documentation
    --------------------
    From ``mssExamples/exKT.m``:

    Script for computation of the Nomoto gain and time constants (K, T) using
    nonlinear least-squares curve fitting. The differential equation

      r_dot + (1/T) * r = (K/T) * delta

    where delta = -delta_R is a step input, has the solution

      r(t) = K * delta_R * ( 1 - e^(-(t/T) )

    Original author: Thor I. Fossen
    Date:      2001-07-18
    Revisions:
      2024-06-21 - Updated to avoid inline functions
    """
    h = 0.1
    x = np.zeros(7)
    time, r = h * np.arange(N), np.zeros(N)
    for i in range(N):
        r[i] = x[2]
        xdot, _ = mariner(x, delta_R)
        x = euler2(xdot, x, h)

    step = np.rad2deg(delta_R)  # fitted in degrees, as upstream

    def model(p: Array) -> Array:
        return p[1] * (1 - np.exp(-time * p[0])) * step

    fit = least_squares(
        lambda p: model(p) - np.rad2deg(r), [0.1, 1], xtol=1e-12, ftol=1e-12
    )
    return {
        "time": time,
        "r": r,
        "r_fit": np.deg2rad(model(fit.x)),
        "K": float(fit.x[1]),
        "T": float(1 / fit.x[0]),
        "delta_R": delta_R,
    }


_TIME = "Time (s)"


def plotExFeedback(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Plot the state and input of ``exFeedback``."""
    t = data["time"]
    with figures(basename, display) as new:
        figure = new(1, "State feedback", (9, 7))
        axes = panel(figure, 2, 1, 1, xlabel=_TIME, title="$x$")
        axes.plot(t, data["x"], label="State")
        axes.plot(t, np.full(t.size, data["r"]), label="Reference")
        legend(axes)
        axes = panel(figure, 2, 1, 2, xlabel=_TIME, title="$u$")
        axes.plot(t, data["u"])
    return new.figures


def plotExIntWindup(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Compare the controllers of ``exIntWindup`` with and without anti-windup."""
    t = data["time"]
    with figures(basename, display) as new:
        figure = new(1, "Integral anti-windup", (9, 8))
        titles = ("State $x$", "Integral state $z$", "Control $u$")
        for row, (name, title) in enumerate(zip("xzu", titles, strict=True)):
            axes = panel(figure, 3, 1, row + 1, xlabel=_TIME, title=title)
            axes.plot(t, data[name + "1"], label="Without anti-windup")
            axes.plot(t, data[name + "2"], label="With anti-windup")
            legend(axes)
    return new.figures


def plotExLQFinHor(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Plot the finite-horizon LQ controller of ``exLQFinHor``."""
    t, h = data["time"], data["h"]
    with figures(basename, display) as new:
        figure = new(1, "Finite-horizon LQ control", (10, 11))
        axes = panel(
            figure, 4, 1, 1, xlabel=_TIME, title="Output response to input r(t)"
        )
        axes.plot(t, data["x"], label=("$x_1$", "$x_2$"))
        axes.plot(t, data["x_ref"], "-.", label=("$x_{r1}$", "$x_{r2}$"))
        legend(axes)
        axes = panel(figure, 4, 1, 2, xlabel=_TIME, ylabel="Control input")
        axes.plot(t, data["u"], label="$u$")
        legend(axes)
        axes = panel(figure, 4, 1, 3, xlabel=_TIME, title="Dynamic behavior of P(t)")
        axes.plot(t, data["p11"], color=BLACK, label="$p_{11}$")
        axes.plot(t, data["p12"], "-.", label="$p_{12}$")
        axes.plot(t, data["p22"], "--", color=BLACK, label="$p_{22}$")
        legend(axes)
        axes = panel(figure, 4, 1, 4, xlabel=_TIME, title="Dynamic behavior of h(t)")
        axes.plot(t, h[:, 0], "-.", label="$h_{11}$")
        axes.plot(t, h[:, 1], label="$h_{12}$")
        legend(axes)
    return new.figures


def plotExKT(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Plot the Nomoto model fitted by ``exKT`` and the residuals."""
    t, r, r_fit = data["time"], data["r"], data["r_fit"]
    delta = f"{np.rad2deg(data['delta_R']):g} deg"
    with figures(basename, display) as new:
        figure = new(1, "Nomoto model fit", (10, 7))
        axes = panel(
            figure,
            2,
            1,
            1,
            xlabel=_TIME,
            ylabel="r (deg/s)",
            title=rf"Least-squares fit of the Mariner for $\delta$ = {delta}",
        )
        axes.plot(t, np.rad2deg(r), color=BLACK, linewidth=2, label="Nonlinear model")
        label = "Estimated 1st-order Nomoto model"
        axes.plot(t, np.rad2deg(r_fit), color=RED, linewidth=2, label=label)
        axes.legend(loc="lower right")
        axes = panel(
            figure,
            2,
            1,
            2,
            xlabel=_TIME,
            ylabel="Residuals (deg/s)",
            title="Residuals",
        )
        axes.plot(t, np.rad2deg(r - r_fit), color=BLUE)
    return new.figures


def plotExQuadProg(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Plot the cubic path of ``exQuadProg``: x(t), y(t), the path and speed."""
    t, x, y = data["t"], data["x"], data["y"]
    with figures(basename, display) as new:
        figure = new(1, "Cubic path", (8, 11))
        for row, (values, name) in enumerate(((x, "x(t) (m)"), (y, "y(t) (m)"))):
            panel(figure, 4, 1, row + 1, xlabel=_TIME, ylabel=name).plot(t, values)
        axes = panel(figure, 4, 1, 3, xlabel="y (m)", ylabel="x (m)", title="Path")
        axes.plot(data["y_wp"], data["x_wp"], "o", color=RED, label="Waypoints")
        axes.plot(y, x, color=BLUE, label="Path")
        axes.set_aspect("equal", adjustable="datalim")
        legend(axes)
        axes = panel(figure, 4, 1, 4, xlabel=_TIME, ylabel="U(t) (m/s)")
        axes.plot(t, data["U"])
    return new.figures


def plotExRefMod(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Compare the reference models of ``exRefMod``."""
    t = data["time"]
    delta, v_max = data["delta"], data["v_max"]
    lines = (
        ("y1", "-", BLUE, "Linear damping"),
        ("y2", "--", BLACK, rf"Nonlinear damping ($\delta$ = {delta:.1f})"),
        ("y3", "-.", RED, f"Velocity saturation ($v_{{max}}$ = {v_max:.1f} m/s)"),
    )
    title = "Reference Model with Nonlinear Damping and Velocity Saturation"
    with figures(basename, display) as new:
        figure = new(1, "Reference models", (10, 8))
        for column, ylabel in enumerate(("Position (m)", "Velocity (m/s)")):
            axes = panel(figure, 2, 1, column + 1, xlabel=_TIME, ylabel=ylabel)
            for name, style, color, label in lines:
                axes.plot(t, data[name][:, column], style, color=color, label=label)
            if column == 0:
                axes.set_title(title)
            else:
                axes.axhline(v_max, color=BLACK, linewidth=1)
            axes.legend(loc="best")
    return new.figures


def _sliding_mode(figure: Figure, rows: int, data: Mapping) -> None:
    """Yaw angle, yaw rate and rudder angle with what is desired of them."""
    t, xd = data["time"], data["xd"]
    for row, (first, second, labels, title) in enumerate(
        (
            (data["psi"], xd[:, 0], ("Actual", "Desired"), "yaw angles (deg)"),
            (data["r"], xd[:, 1], ("Actual", "Desired"), "yaw rates (deg/s)"),
            (data["delta"], data["delta_c"], ("Actual", "Commanded"), None),
        )
    ):
        title = (
            f"Actual and desired {title}"
            if title
            else "Actual and commanded rudder angles (deg)"
        )
        axes = panel(figure, rows, 1, row + 1, xlabel=_TIME, title=title)
        axes.plot(t, np.rad2deg(first), label=labels[0])
        axes.plot(t, np.rad2deg(second), label=labels[1])
        legend(axes)


def plotExSMC(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Plot the sliding-mode controller of ``exSMC``."""
    with figures(basename, display) as new:
        _sliding_mode(new(1, "Sliding-mode control", (9, 8)), 3, data)
    return new.figures


def plotExSTA(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Plot the super-twisting controller of ``exSTA``."""
    t = data["time"]
    with figures(basename, display) as new:
        figure = new(1, "Super-twisting control", (9, 11))
        _sliding_mode(figure, 4, data)
        axes = panel(figure, 4, 1, 4, xlabel=_TIME, title="STW variables")
        axes.plot(t, data["alpha"], color=RED, label=r"$\alpha$")
        axes.plot(t, 1000 * data["beta"], ":", color=BLUE, label=r"1000 $\beta$")
        axes.plot(t, 100 * data["v"], "-.", color=BLACK, label="100 $v$")
        legend(axes)
    return new.figures
