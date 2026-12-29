"""Closed-loop ship and rig simulations, ported from the MSS ``SIM*.m`` scripts.

Each function runs the loop of the script with the same name and returns a
dictionary of time histories, with one row per sample and angles in radians.
The menus of MATLAB become arguments;
``msspy.plotting`` draws the figures.

The measurement noise is drawn from ``rng``; pass a generator for repeatable
results.
"""

from collections.abc import Callable
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize

from .._simulation import RandomSource, records, time_vector
from ..gnc.allocation import allocPseudoinverse
from ..gnc.control import PIDnonlinearMIMO, headingAutopilot
from ..gnc.guidance import LOSchi, Waypoints
from ..gnc.navigation import EKF_5states
from ..gnc.reference_models import LOSobserver, refModel
from ..gnc.utils import sat
from ..library.kinematics import Hmtrx, Rzyx, eulerang, ssa
from ..library.modeling import thrConfig
from ..library.numerical_methods import euler2, invQR, rk4
from ..library.signal_filters import lowPassFilter
from ..library.wave_response import waveInitialization, waveMotionRAO
from . import run_module
from .semisub import rig
from .ship import (
    Lcontainer,
    clarke83,
    container,
    frigate,
    mariner,
    navalvessel,
    northernClipper,
    osv,
    tanker,
    tankerSteering,
    zeefakkel,
)

Array = NDArray[np.float64]


def SIMclarke83(T_final: float = 140) -> dict:
    """PD heading control of the Clarke (1983) model, with a 10 degree setpoint.

    Fields: ``time``, ``eta = [x, y, psi]`` and ``nu = [u, v, r]``.

    Parameters
    ----------
    T_final
        Simulated time (s).
    """
    h = 0.05
    psi_ref = np.deg2rad(10)
    w_n = 0.1
    Kp, Kd = w_n**2, 2 * w_n

    L, B, T, Cb = 100, 20, 10, 0.8
    R66 = 0.27 * L
    xg = -3

    eta, nu = np.zeros(3), np.zeros(3)
    data = records(time_vector(T_final, h), eta=3, nu=3)
    for i in range(data["time"].size):
        U = np.hypot(nu[0], nu[1])
        M, N = clarke83(U, L, B, T, Cb, R66, xg)
        tau = np.array(
            [1000000, 0, M[2, 2] * (Kp * ssa(psi_ref - eta[2]) - Kd * nu[2])]
        )
        nudot = np.linalg.solve(M, tau - N @ nu)
        data["eta"][i] = eta
        data["nu"][i] = nu
        nu = nu + h * nudot
        eta = eta + h * Rzyx(0, 0, eta[2]) @ nu
    return data


def SIMcontainer(T_final: float = 600) -> dict:
    """PD heading control of the nonlinear and linearized container ships.

    Fields: ``time``, ``x1`` (see ``container``) and ``x2`` (see ``Lcontainer``).

    Parameters
    ----------
    T_final
        Simulated time (s).
    """
    h = 0.1
    Kp, Td = 1, 10

    x1 = np.array([7.0, 0, 0, 0, 0, 0, 0, 0, 0, 70])
    x2 = np.array([7.0, 0, 0, 0, 0, 0, 0, 0, 0])
    data = records(time_vector(T_final, h), x1=10, x2=9)
    for i in range(data["time"].size):
        r, psi = x1[2], x1[5]
        delta_c = -Kp * (ssa(psi - np.deg2rad(5)) + Td * r)
        n_c = 70
        data["x1"][i] = x1
        data["x2"][i] = x2
        x1 = rk4(lambda x, u: container(x, u)[0], h, x1, [delta_c, n_c])
        x2 = rk4(lambda x, u: Lcontainer(x, u)[0], h, x2, delta_c)
    return data


def _nomoto_autopilot(
    model: Callable[..., Any],
    T_final: float,
    U: float,
    T: float,
    K: float,
    setpoints: tuple,
    euler: bool,
) -> dict:
    """PID heading autopilot with reference model, for a Nomoto ship model."""
    h = 0.05
    delta_max = np.deg2rad(30)
    wn_d, zeta_d = 0.1, 1.0
    r_max = np.deg2rad(5.0)

    wn, zeta = 0.5, 1.0
    Kp = (T / K) * wn**2
    Kd = (T / K) * (2 * zeta * wn - 1 / T)
    Td = Kd / Kp
    Ti = 10 / wn

    psi = r = delta = psi_int = 0.0
    psi_d, r_d, a_d = psi, r, 0.0
    data = records(
        time_vector(T_final, h),
        psi=1,
        r=1,
        delta=1,
        delta_c=1,
        psi_d=1,
        r_d=1,
    )
    for i, t in enumerate(data["time"]):
        psi_ref = np.deg2rad(setpoints[1] if t > 100 else setpoints[0])
        psi_d, r_d, a_d = refModel(
            psi_d, r_d, a_d, psi_ref, r_max, zeta_d, wn_d, h, True
        )
        delta_c = (
            (T / K) * a_d
            + (1 / K) * r_d
            - Kp * (ssa(psi - psi_d) + Td * (r - r_d) + (1 / Ti) * psi_int)
        )
        delta_c = sat(delta_c, delta_max)
        rates = model(r, U, delta, delta_c)

        for name, value in zip(
            ("psi", "r", "delta", "delta_c", "psi_d", "r_d"),
            (psi, r, delta, delta_c, psi_d, r_d),
            strict=True,
        ):
            data[name][i] = value

        if euler:
            psi, r, delta = (
                euler2(rate, state, h)
                for rate, state in zip(rates, (psi, r, delta), strict=True)
            )
        else:
            psi, r, delta = (
                state + h * rate
                for rate, state in zip(rates, (psi, r, delta), strict=True)
            )
        psi_int = psi_int + h * ssa(psi - psi_d)
    return data


def SIMfrigate(T_final: float = 300) -> dict:
    """Heading autopilot of the frigate, with setpoints 30 and then 70 degrees.

    Fields: ``time``, ``psi``, ``r``, ``delta``, ``delta_c``, ``psi_d``, ``r_d``.

    Parameters
    ----------
    T_final
        Simulated time (s).
    """
    return _nomoto_autopilot(frigate, T_final, 10, 27.0, 0.18, (30, 70), True)


def SIMzeefakkel(T_final: float = 500) -> dict:
    """Heading autopilot of the Zeefakkel, with setpoints -100 and then 60 degrees.

    Fields: ``time``, ``psi``, ``r``, ``delta``, ``delta_c``, ``psi_d``, ``r_d``.

    Parameters
    ----------
    T_final
        Simulated time (s).
    """
    return _nomoto_autopilot(zeefakkel, T_final, 6, 31.0, 0.5, (-100, 60), False)


def SIMmariner(
    T_final: float = 3000, ControlFlag: int = 1, *, rng: RandomSource | None = None
) -> dict:
    """Heading autopilot or LOS path following of the Mariner ship.

    Fields: ``time``, ``x`` (see ``mariner``), ``psi_d``, ``r_d``, ``chi_d``,
    ``omega_chi_d``, ``delta_c``, ``U_hat``, ``chi_hat`` and ``omega_chi_hat``,
    and for the plots ``ControlFlag``, ``wayPoints`` (North, East), ``R_switch``
    and ``U0``.

    Parameters
    ----------
    T_final
        Simulated time (s).
    ControlFlag
        Control law:
        1: heading autopilot
        2: LOS path following of the waypoints
    """
    if ControlFlag not in (1, 2):
        raise ValueError("ControlFlag must be 1 or 2")
    rng = np.random.default_rng() if rng is None else rng
    h = 0.05
    Z = 2  # ratio of the propagation and measurement rates

    wpt = Waypoints(
        x=[0, 2000, 5000, 3000, 6000, 10000], y=[0, 0, 5000, 8000, 12000, 12000]
    )
    Delta_h, R_switch, K_f = 500, 400, 0.2
    psi0 = np.arctan2(wpt.y[1] - wpt.y[0], wpt.x[1] - wpt.x[0])

    wn, T, K = 0.05, 107.3, 0.185
    Kp = (T / K) * wn**2
    Td = T / (K * Kp) * (2 * 1 * wn - 1 / T)
    Ti = 10 / wn
    wn_d, zeta_d = 0.1, 1.0
    r_max = np.deg2rad(1.0)

    x = np.array([0, 0, 0, 0, 0, psi0, 0])
    U0 = 7.7175
    e_int = delta_c = 0.0
    psi_d, chi_d = x[5], x[5]
    omega_chi_d = r_d = a_d = 0.0
    x_prd_init = np.array([x[3], x[4], U0, x[5], 0])
    x_prd = x_prd_init

    losCourse, ekf = LOSchi(), EKF_5states()
    data = records(
        time_vector(T_final, h),
        x=7,
        psi_d=1,
        r_d=1,
        chi_d=1,
        omega_chi_d=1,
        delta_c=1,
        U_hat=1,
        chi_hat=1,
        omega_chi_hat=1,
    )
    for i, t in enumerate(data["time"]):
        r = x[2] + 0.0001 * rng.standard_normal()
        xpos = x[3] + 0.01 * rng.standard_normal()
        ypos = x[4] + 0.01 * rng.standard_normal()
        psi = x[5] + 0.0001 * rng.standard_normal()
        U_hat, chi_hat, omega_chi_hat = x_prd[2:5]

        if ControlFlag == 1:
            psi_ref = psi0
            if t > 100:
                psi_ref = np.deg2rad(30)
            if t > 1000:
                psi_ref = np.deg2rad(-30)
            e = ssa(psi - psi_d)
            delta_PID = (
                (T / K) * a_d
                + (1 / K) * r_d
                - Kp * (e + Td * (r - r_d) + (1 / Ti) * e_int)
            )
            psi_d, r_d, a_d = refModel(
                psi_d, r_d, a_d, psi_ref, r_max, zeta_d, wn_d, h, True
            )
        else:
            chi_ref, _ = losCourse(xpos, ypos, Delta_h, R_switch, wpt)
            chi_d, omega_chi_d = LOSobserver(chi_d, omega_chi_d, chi_ref, h, K_f)
            omega_chi_d = sat(omega_chi_d, np.deg2rad(1))
            e = ssa(chi_hat - chi_d)
            delta_PID = (1 / K) * omega_chi_d - Kp * (
                e + Td * (omega_chi_hat - omega_chi_d) + (1 / Ti) * e_int
            )
        delta_c = sat(delta_c, np.deg2rad(40))

        data["x"][i] = x
        for name, value in (
            ("psi_d", psi_d),
            ("r_d", r_d),
            ("chi_d", chi_d),
            ("omega_chi_d", omega_chi_d),
            ("delta_c", delta_c),
            ("U_hat", U_hat),
            ("chi_hat", chi_hat),
            ("omega_chi_hat", omega_chi_hat),
        ):
            data[name][i] = value

        x = rk4(lambda x, u: mariner(x, u)[0], h, x, delta_c)
        e_int = e_int + h * e
        delta_c = delta_c + h * (delta_PID - delta_c) / 1.0
        x_prd = ekf(
            xpos,
            ypos,
            h,
            Z,
            "NED",
            100 * np.diag([0.1, 0.1]),
            1000 * np.diag([1, 1]),
            0.00001,
            0.00001,
            x_prd_init,
        )
    data.update(
        ControlFlag=ControlFlag,
        wayPoints=np.column_stack((wpt.x, wpt.y)),
        R_switch=R_switch,
        U0=U0,
    )
    return data


def SIMnavalvessel(T_final: float = 600, *, rng: RandomSource | None = None) -> dict:
    """PD heading control of the naval vessel, with a 20 degree setpoint.

    Fields: ``time``, ``x`` (see ``navalvessel``), ``tauN``, ``U``,
    ``position`` (North, East) and ``psi_d``.

    Parameters
    ----------
    T_final
        Simulated time (s).
    """
    rng = np.random.default_rng() if rng is None else rng
    h = 0.05
    Kp, Td = 1e6, 1
    w_n = 0.01
    psi_ref = np.deg2rad(20)

    x = np.array([6.0, 0, 0, 0, 0, 0])
    eta = np.zeros(3)
    xf_psi_d = eta[2]
    data = records(time_vector(T_final, h), x=6, tauN=1, U=1, position=2, psi_d=1)
    for i in range(data["time"].size):
        r = x[3] + 0.001 * rng.standard_normal()
        psi = x[5] + 0.001 * rng.standard_normal()
        xf_psi_d, psi_d = lowPassFilter(xf_psi_d, psi_ref, w_n, h)
        tauN = -Kp * (ssa(psi - psi_d) + Td * r)
        xdot, U = navalvessel(x, [1e5, 0, 0, tauN])

        data["x"][i] = x
        data["tauN"][i] = tauN
        data["U"][i] = U
        data["position"][i] = eta[:2]
        data["psi_d"][i] = psi_d

        x = euler2(xdot, x, h)
        eta = eta + h * Rzyx(0, 0, psi) @ x[[0, 1, 3]]
    return data


def SIMnorthernClipper(
    T_final: float = 500, *, rng: RandomSource | None = None
) -> dict:
    """Dynamic positioning of the Northern Clipper with six thrusters.

    Fields: ``time``, ``nu = [u, v, r]``, ``eta = [x, y, psi]``, ``n`` and
    ``n_c`` (propeller speeds and their commands), and the yaw setpoint
    ``psi_ref`` and the speed limits ``n_max``.

    Parameters
    ----------
    T_final
        Simulated time (s).
    """
    rng = np.random.default_rng() if rng is None else rng
    h = 0.1
    Vc, betaVc = 0.5, np.deg2rad(20)
    eta_ref = np.array([5, 5, np.deg2rad(50)])
    wn = np.diag([0.1, 0.1, 0.2])
    zeta = np.diag([1.0, 1, 1])
    T_f = 10
    M = northernClipper()[2]

    L = 76.2
    T_n = 1
    n_max = np.array([250.0, 250, 250, 250, 160, 160])
    K_thr = np.diag([3.2, 3.2, 3.2, 3.2, 31.2, 31.2])
    T_thr = thrConfig(
        ["T", "T", "T", "T", "M", "M"],
        [30, 22, -22, -30, -L / 2, -L / 2],
        [0, 0, 0, 0, 8, -8],
    )
    W = np.eye(6)

    eta, nu, n = np.zeros(3), np.zeros(3), np.zeros(6)
    controller = PIDnonlinearMIMO()
    data = records(time_vector(T_final, h), nu=3, eta=3, n=6, n_c=6)
    for i in range(data["time"].size):
        eta[0] += 0.01 * rng.standard_normal()
        eta[1] += 0.01 * rng.standard_normal()
        eta[2] += 0.0001 * rng.standard_normal()

        u_c = Vc * np.cos(betaVc - eta[2])
        v_c = Vc * np.sin(betaVc - eta[2])
        nu_r = nu - np.array([u_c, v_c, 0])

        tau_PID = controller(eta, nu, eta_ref, M, wn, zeta, T_f, h)
        u_alloc = allocPseudoinverse(K_thr, T_thr, W, tau_PID)
        n_c = np.sign(u_alloc) * np.sqrt(np.abs(u_alloc))

        n = np.clip(n, -n_max, n_max)
        tau = T_thr @ K_thr @ (np.abs(n) * n)

        xdot = northernClipper(np.concatenate((eta, nu_r)), tau)[0]
        ndot = (n_c - n) / T_n

        data["nu"][i] = nu
        data["eta"][i] = eta
        data["n"][i] = n
        data["n_c"][i] = n_c

        nu = nu + h * xdot[3:6]
        eta = eta + h * Rzyx(0, 0, eta[2]) @ nu
        n = np.clip(n + h * ndot, -n_max, n_max)
    data.update(psi_ref=eta_ref[2], n_max=n_max)
    return data


def SIMtanker(T_final: float = 2000) -> dict:
    """PID heading control of the tanker in water of 100 m depth.

    The heading setpoint steps from 0 to 5 degrees at 600 s. Fields: ``time``,
    ``x`` (see ``tanker``), ``U``, the setpoint ``psi_ref``, and the rudder and
    shaft speed commands ``delta_c`` and ``n_c``.

    Parameters
    ----------
    T_final
        Simulated time (s).
    """
    h = 0.1
    water_depth = 100
    psi_ref = np.deg2rad(5)
    turn_time = 600
    n_c = 70  # shaft speed command (rpm)
    wn, zeta = 0.07, 0.9  # PID
    wn_d, r_max = 0.02, np.deg2rad(0.2)  # reference model
    U_design, n_design = 7.1, 70

    # steering gains when going straight ahead at the design speed
    x_design = [U_design, 0, 0, 0, 0, 0, 0, n_design]
    steering = tankerSteering(x_design, [0, n_design, water_depth])
    tauN_max = steering["K_delta"] * steering["delta_max"]

    x = np.array([7.0, 0, 0, 0, 0, 0, 0, 60])
    controller = headingAutopilot()
    data = records(time_vector(T_final, h), x=8, U=1, psi_ref=1, delta_c=1, n_c=1)
    for i, t in enumerate(data["time"]):
        r, psi = x[2], x[5]
        psi_ref_i = psi_ref if t >= turn_time else 0.0
        tauN = controller(
            psi, r, psi_ref_i, r_max, steering["M66"], wn, zeta, h, wn_d, tauN_max
        )
        # the rudder angle is opposite to the positive yaw command
        delta_c = sat(-tauN / steering["K_delta"], steering["delta_max"])
        ui = [delta_c, n_c, water_depth]

        data["x"][i] = x
        data["U"][i] = np.hypot(x[0], x[1])
        data["psi_ref"][i] = psi_ref_i
        data["delta_c"][i] = delta_c
        data["n_c"][i] = n_c

        x = rk4(lambda x, u: tanker(x, u)[0], h, x, ui)
    return data


def SIMsemisub(T_final: float = 200, *, rng: RandomSource | None = None) -> dict:
    """Dynamic positioning of the semisubmersible in an ocean current.

    Fields: ``time``, ``eta`` and ``nu`` (measured, at the coordinate origin in
    the middle of the design waterline), and the yaw setpoint ``psi_d``.

    Parameters
    ----------
    T_final
        Simulated time (s).
    """
    rng = np.random.default_rng() if rng is None else rng
    model = rig("CG")
    r_bG = -np.ravel(model.r_bW)  # from the waterline origin to the CG

    h = 0.1
    nu_c = np.array([-1.0, -0.2, 0, 0, 0, 0])
    psi_d = np.deg2rad(10)
    eta_ref = np.array([0, 0, psi_d])
    wn = np.diag([0.20, 0.20, 0.25])  # surge, sway and yaw
    zeta = np.diag([1.0, 1.0, 0.75])
    T_f = 12

    eta = np.array([0, 0, 0, np.deg2rad(10), np.deg2rad(5), 0])
    nu = np.zeros(6)

    # from the CG to the origin: nu_CG = H nu, and linearized eta_CG = H eta
    H = Hmtrx(r_bG)
    M = H.T @ model.M @ H
    D = H.T @ model.D @ H
    G = H.T @ model.G @ H
    Minv = invQR(M)

    controller = PIDnonlinearMIMO()
    data = records(time_vector(T_final, h), eta=6, nu=6)
    for i, t in enumerate(data["time"]):
        eta[0] += 0.01 * rng.standard_normal()
        eta[1] += 0.01 * rng.standard_normal()
        eta[5] += 0.0001 * rng.standard_normal()

        if t > 100:
            eta_ref = np.array([0, 0, -psi_d])
        tau_thr = controller(eta, nu, eta_ref, M, wn, zeta, T_f, h)

        data["eta"][i] = eta
        data["nu"][i] = nu

        nudot = Minv @ (tau_thr - D @ (nu - nu_c) - G @ eta)
        J = eulerang(*eta[3:6])[0]
        nu = nu + h * nudot
        eta = eta + h * J @ nu
    data["psi_d"] = psi_d
    return data


def _optimalAlloc(
    tau: Array,
    lb: Array,
    ub: Array,
    previous: Array,
    l_x: Array,
    l_y: Array,
    K_thr: Array,
    h: float,
) -> np.ndarray:
    """Allocate ``tau`` to the azimuth angles and squared propeller speeds.

    Return ``[alpha; u]`` minimizing Fossen's (2027, Section 15.1.4) cost within
    the bounds and rate limits. SLSQP replaces the SQP of ``fmincon``.
    """
    rate_max = np.array([0.3, 0.3, 0.1, 0.1, 0.1, 0.1])
    lb, ub = lb.copy(), ub.copy()
    lb[:6] = np.maximum(lb[:6], previous - h * rate_max)
    ub[:6] = np.minimum(ub[:6], previous + h * rate_max)

    thrust_max = np.diag(K_thr)
    force_max = np.sum(thrust_max)
    tau_scale = np.array([force_max, force_max, np.hypot(l_x, l_y) @ thrust_max])
    tau_scaled = tau / tau_scale

    def tau_thr(q: Array) -> Array:
        T_thr = thrConfig(["T", "T", q[0], q[1]], l_x, l_y)
        return (T_thr @ (K_thr @ q[2:6])) / tau_scale

    def cost(x: Array) -> float:
        delta = x[:6] - previous
        return (
            np.sum(x[2:6] ** 2)
            + 1000 * np.sum(x[6:] ** 2)
            + np.sum(delta[:2] ** 2)
            + 0.1 * np.sum(delta[2:] ** 2)
        )

    # The previous command and its slack are a feasible start
    x0 = np.concatenate((previous, tau_scaled - tau_thr(previous)))
    solution = minimize(
        cost,
        x0,
        method="SLSQP",
        bounds=list(zip(lb, ub, strict=True)),
        constraints={
            "type": "eq",
            "fun": lambda x: tau_thr(x[:6]) + x[6:] - tau_scaled,
        },
        options={"ftol": 1e-12, "maxiter": 100},
    ).x

    if np.all(np.isfinite(solution[:6])):
        candidate = np.clip(solution[:6], lb[:6], ub[:6])
        slack = tau_scaled - tau_thr(candidate)
        if cost(np.concatenate((candidate, slack))) <= cost(x0):
            return candidate
    return previous


def SIMosv(
    T_final: float = 180, ALLOC: int = 1, *, rng: RandomSource | None = None
) -> dict:
    """Dynamic positioning of the offshore supply vessel with four thrusters.

    The waves add wave-frequency motion to the low-frequency
    motion of the model; their phases are drawn from ``rng``, by default a
    generator seeded with 1.

    Fields: ``time``, ``eta``, ``nu``, ``ui = [n1, n2, n3, n4, alpha3,
    alpha4]``, ``eta_WF``, ``nu_WF``, ``eta_total`` and ``nu_total``, and the
    limits ``n_max`` and ``az_max``.

    Parameters
    ----------
    T_final
        Simulated time (s).
    ALLOC
        Control allocation:
        0: pseudoinverse, with fixed azimuth angles
        1: optimal allocation of the thrusts and azimuth angles
    """
    if ALLOC not in (0, 1):
        raise ValueError("ALLOC must be 0 or 1")
    rng = np.random.default_rng(1) if rng is None else rng
    alpha_fixed = np.deg2rad([-60, 60])
    h = 0.05
    Vc, betaVc = 0.5, np.deg2rad(-140)
    environment = {
        "spectrumType": "JONSWAP",
        "w0": 1.0,
        "Hs": 2.5,
        "spreadingFlag": False,
        "numFreqIntervals": 100,
        "numDirections": 1,
    }
    beta_wave = np.deg2rad(130)
    omega_powerBased = environment["w0"] / 0.8772

    model = osv()
    _, _, M, thrusters, vessel = model(omega_powerBased=omega_powerBased)
    # The coordinate origin is that of the model: midships on the design waterline
    r_CO_CG = -np.ravel(vessel["main"]["CG"])
    K_max = np.diag(np.ravel(thrusters["K_max"]))
    n_max = np.ravel(thrusters["n_max"])
    l_x, l_y = np.ravel(thrusters["l_x"]), np.ravel(thrusters["l_y"])
    T_thr = thrConfig(["T", "T", *alpha_fixed], l_x, l_y)

    az_max = np.deg2rad(60)
    lb = np.array([-az_max, -az_max, -1, -1, -1, -1, -np.inf, -np.inf, -np.inf])
    ub = -lb
    command = np.concatenate((np.deg2rad([-28, 28]), np.zeros(4)))

    wn = np.diag([0.30, 0.30, 0.30])
    zeta = np.diag([0.50, 0.50, 1.00])
    T_f = 30
    eta = np.array([5, 5, 0, np.deg2rad(5), np.deg2rad(2), 0])
    nu = np.zeros(6)
    x = np.concatenate((nu, eta))

    controller = PIDnonlinearMIMO()
    data = records(time_vector(T_final, h), eta=6, nu=6, ui=6)
    for i, t in enumerate(data["time"]):
        eta_ref = np.array([0, 0, np.deg2rad(40) if t > 50 else 0])
        tau = controller(eta, nu, eta_ref, M, wn, zeta, T_f, h)

        if ALLOC == 0:
            alpha_c = alpha_fixed
            u_c = allocPseudoinverse(K_max, T_thr, np.eye(4), tau[[0, 1, 5]])
            u_c = sat(u_c, 1)
        else:
            command = _optimalAlloc(tau[[0, 1, 5]], lb, ub, command, l_x, l_y, K_max, h)
            alpha_c, u_c = command[:2], command[2:]
        u_c = n_max**2 * u_c
        n_c = np.sign(u_c) * np.sqrt(np.abs(u_c))
        ui = np.concatenate((n_c, alpha_c))

        data["eta"][i] = eta
        data["nu"][i] = nu
        data["ui"][i] = ui
        x = rk4(lambda x, *a: model(x, *a)[0], h, x, ui, Vc, betaVc, omega_powerBased)
        nu, eta = x[:6], x[6:]

    eta_WF = np.zeros_like(data["eta"])
    nu_WF = np.zeros_like(data["nu"])
    _, waveModel = waveInitialization(vessel, environment, "motion", rng=rng)
    Hinv = Hmtrx(r_CO_CG)
    for i, t in enumerate(data["time"]):
        eta, nu = data["eta"][i], data["nu"][i]
        eta_WF_CG, nu_WF_CG, _, _, waveModel = waveMotionRAO(
            t, waveModel, nu[0], eta[5], beta_wave
        )
        J = eulerang(*eta[3:])[0]
        eta_WF[i] = J @ Hinv @ eta_WF_CG
        nu_WF[i] = Hinv @ nu_WF_CG

    data.update(
        eta_WF=eta_WF,
        nu_WF=nu_WF,
        eta_total=data["eta"] + eta_WF,
        nu_total=data["nu"] + nu_WF,
        n_max=n_max,
        az_max=az_max,
    )
    return data


# Starting values of the command line, where they differ from the
# defaults of the functions
SETTINGS = {
    "SIMmariner": {"ControlFlag": 2},  # path following
}


if __name__ == "__main__":
    raise SystemExit(run_module(__name__))
