"""Closed-loop ship and rig simulations, ported from the MSS ``SIM*.m`` scripts.

Each function runs the loop of the script with the same name and returns a
dictionary of time histories, with one row per sample and angles in radians.
The menus of MATLAB become arguments. The
figures of ``SIMname`` are drawn by ``plotSIMname``, in this module.

The measurement noise is drawn from ``rng``; pass a generator for repeatable
results.
"""

from collections.abc import Callable, Mapping
from pathlib import Path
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
from ..library.animation import FuncAnimation, animateShip
from ..library.kinematics import Hmtrx, Rzyx, eulerang, ssa
from ..library.modeling import thrConfig
from ..library.numerical_methods import euler2, invQR, rk4
from ..library.plotting import (
    AQUA,
    BLACK,
    BLUE,
    ORANGE,
    RED,
    Axes,
    Figure,
    figures,
    legend,
    limit_lines,
    panel,
    straight_lines_and_circles,
)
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

    MATLAB documentation
    --------------------
    From ``CRAFT/SHIP/SIMclarke83.m``:

    This script simulates a ship, characterizing its dynamics based on
    specified main dimensions: length (L), breadth (B), and draft (T). It
    uses hydrodynamic data based on:

    Reference:
      D. Clarke, P. Gedling, and G. Hine (1983). The application of manoeuvring
      criteria in hull design using linear theory. Transactions of the Royal
      Institution of Naval Architects, Vol. 125, pp. 45-68.

    Dependencies:
      clarke83.m - Function implementing Clarke's linear maneuvering model.

    Original author: Thor I. Fossen
    Date:   2020-10-22
    Revisions:
      2024-03-27 : Using forward and backward Euler to integrate xdot.
                   Added animation of the ship North-East positions.
      2024-04-19 : Enhanced compatibility with GNU Octave.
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

    MATLAB documentation
    --------------------
    From ``CRAFT/SHIP/SIMcontainer.m``:

    This script simulates the dynamics of a container ship under feedback
    control. The script concurrently simulates the ship using both a linear
    model, defined in 'Lcontainer.m', and a nonlinear model, defined in
    'container.m'. The outcomes of both simulations are then plotted side by
    side for comparative analysis.

    Dependencies:
      container.m     - Nonlinear container ship model
      Lcontainer.m    - Linearized container ship model
      rk4.m           - RK4 integrations method

    Original author: Thor I. Fossen
    Date:      2018-07-21
    Revisions:
      2024-04-19: Enhanced compatibility with GNU Octave.
      2024-07-10: Improved numerical accuracy by replacing Euler's method with RK4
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

    MATLAB documentation
    --------------------
    From ``CRAFT/SHIP/SIMfrigate.m``:

    This script simulates a heading-controlled frigate with a length of
    100 meters, employing a PID control strategy with reference feedforward.
    The frigate's dynamics is modeled using the Norrbin (1963) nonlinear
    model, providing realistic simulation of naval vessel behavior under
    various control scenarios.

    Dependencies:
      frigate.m   - Frigate dynamics
      refModel.m  - Reference model for autopilot systems

    Original author: Thor I. Fossen
    Date:       2024-04-20
    Revisions:
    """
    return _nomoto_autopilot(frigate, T_final, 10, 27.0, 0.18, (30, 70), True)


def SIMzeefakkel(T_final: float = 500) -> dict:
    """Heading autopilot of the Zeefakkel, with setpoints -100 and then 60 degrees.

    Fields: ``time``, ``psi``, ``r``, ``delta``, ``delta_c``, ``psi_d``, ``r_d``.

    Parameters
    ----------
    T_final
        Simulated time (s).

    MATLAB documentation
    --------------------
    From ``CRAFT/SHIP/SIMzeefakkel.m``:

    This script simulates a heading-controlled ship, the Zeefakkel with a
    length of 45 meters, employing a PID control strategy with reference
    feedforward. The ship dynamics is modeled using the Norrbin (1963)
    nonlinear model, providing realistic simulation of the ship turning
    behavior under various control scenarios.

    Dependencies:
      zeefakkel.m - Craft dynamics
      refModel.m  - Reference model for autopilot systems

    Original author: Thor I. Fossen
    Date:       2024-06-10
    Revisions:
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

    MATLAB documentation
    --------------------
    From ``CRAFT/SHIP/SIMmariner.m``:

    This script simulates the dynamic behavior of a Mariner-Class Cargo Vessel,
    length 160.93 m, under PID heading control, and waypoint path-following
    control using a course autopilot (Fossen 2022). The Speed Over Ground
    (SOG) and Course over Ground (COG) are estimated during path following
    using the 5-state Extended Kalman Filter (EKF) by Fossen and Fossen (2021).

    Dependencies:
      mariner.m           - Vessel dynamics.
      EKF_5states.m       - EKF for estimation of SOG and COG.
      refModel.m          - Reference model for autopilot systems.
      LOSchipsi.m         - LOS guidance algorithm for path following.
      LOSobserver.m       - Observer for LOS guidance.
      controlMethods.m    - Menu for choosing control law.

    References:
      T. I. Fossen (2022). Line-of-sight Path-following Control utilizing an
         Extended Kalman Filter for Estimation of Speed and Course over Ground
         from GNSS Positions. Journal of Marine Science and Technology 27,
         pp. 806-813.
      Fossen, T. I. (2027). Handbook of Marine Craft Hydrodynamics and Motion
      Control, 3rd ed., John Wiley & Sons Ltd., Chichester, UK.
      S. Fossen and T. I. Fossen (2021). Five-state Extended Kalman
         Filter for Estimation of Speed Over Ground (SOG), Course Over Ground
         (COG) and Course Rate of Unmanned Surface Vehicles (USVs):
         Experimental Results. Sensors 21(23).

    Original author: Thor I. Fossen
    Date:       2018-07-21
    Revisions:
      2024-03-27: Added animation of the ship's North-East positions.
      2024-04-19: Enhanced compatibility with GNU Octave.
      2024-05-16: Added an option for LOS path-following course control.
      2024-07-10: Improved numerical accuracy by replacing Euler's method with RK4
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

    MATLAB documentation
    --------------------
    From ``CRAFT/SHIP/SIMnavalvessel.m``:

    This script simulates a naval vessel under PD heading control.

    Dependencies:
      navalvessel.m   - Naval vessel dynamics (Blanke and Christensen, 1993).

    Reference:
      M. Blanke and A. Christensen (1993). Rudder-roll damping autopilot
      robustness to sway-yaw-roll couplings. 10th Ship Control
      Systems Symposium, Ottawa, Canada.

    Original author: Thor I. Fossen
    Date:        2019-05-27
    Revisions:
      2024-03-27 : Added animation of the ship North-East positions.
      2024-04-22 : Enhanced compatibility with GNU Octave.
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

    MATLAB documentation
    --------------------
    From ``CRAFT/SHIP/SIMnorthernClipper.m``:

    SIMnorthernClipper simulates nonlinear PID dynamic positioning with
    the 76.2 m Northern Clipper low-speed model and example thruster
    parameters.

    Dependencies:
      northernClipper.m   - Northern Clipper low-speed dynamics.
      PIDnonlinearMIMO.m   - Implements the MIMO nonlinear PID controller.

    Original author: Thor I. Fossen
    Date:       2026-08-12
    Revisions:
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

    MATLAB documentation
    --------------------
    From ``CRAFT/SHIP/SIMtanker.m``:

    Simulate the 304.8 m ESSO OSAKA tanker in calm water. The nonlinear
    surge, sway, yaw, rudder, and shaft dynamics are integrated by RK4.
    The shared PID heading autopilot uses the straight-ahead rudder gain.

    North and east positions describe the model origin projected onto
    the design waterline. The autopilot uses heading and yaw rate.

    Dependencies:
      tanker           - Nonlinear 3-DOF tanker model
      headingAutopilot - PID heading control with a third-order reference model
      rk4              - Fixed-step integration with a held actuator command

    Reference:
      W. B. van Berlekom and T. A. Goddard (1972). Maneuvering of Large
      Tankers. Transactions of SNAME, 80, 264-298.

    Original author: Thor I. Fossen
    Date:      2024-05-02
    Revisions:
      2026-12-21: Clarify the analytical model and waterline convention.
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

    MATLAB documentation
    --------------------
    From ``CRAFT/SHIP/SIMsemisub.m``:

    This script simulates a semisubmersible with two pontoons and four columns.
    rig('CG') supplies the model matrices at CG. The simulator transfers
    them to the selected CO, where eta, nu and the DP wrench are expressed.
    The CO defaults to midships on the design waterline.

    Main characteristics:
      m = 27 162 500 kg (mass)
      H_p = 13.0 m (pontoon height)
      B_p = 12.0 m (pontoon width)
      L_p = 84.6 m (pontoon length)
      Design draft = 23.6 m

    Original author: Thor I. Fossen
    Date:       2019-03-12
    Revisions:
      2020-10-22 : Tuning of the PID controller.
      2020-08-04 : Major updates.
      2024-03-27 : DP control law replaced by PIDnonlinearMIMO.m.
      2024-04-19 : Enhanced compatibility with GNU Octave.
      2026-12-04 : Integrate at CG using rig('CG') and use a selectable CO
                   for DP and logging, with the design waterline as default.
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

    MATLAB documentation
    --------------------
    From ``CRAFT/SHIP/SIMosv.m``:

    SIMosv simulates dynamic positioning of the 82.8 m supply vessel in a constant
    ocean current, with wave-frequency (WF) motion from supply.mat.
    osv.m evaluates the low-frequency (LF), power-based hull dynamics from
    supply.mat. The state, DP setpoint, inertia used for PID tuning, and thruster
    lever arms refer to the selected CO, which defaults to midships on the
    design waterline.

    The DP controller receives the LF state directly. Motion RAOs supply eta_WF
    and nu_WF for the plotted total motion (Fossen 2027, Chapter 10). Set
    environment.Hs = 0 for the current-only case.

    PIDnonlinearMIMO implements Fossen (2027, Algorithm 15.2). Allocation uses
    either a fixed-azimuth pseudoinverse with RPM saturation (ALLOC = 0) or
    constrained optimization with fmincon (ALLOC = 1, MATLAB Optimization
    Toolbox) as described in Fossen (2027, Section 15.1.4). GNU Octave selects
    ALLOC = 0 automatically.

    References:
      Fossen, T. I. (2027). Handbook of Marine Craft Hydrodynamics and Motion
        Control, 3rd ed., John Wiley & Sons Ltd., Chapter 15, Motion Control Systems.

      Fossen, T. I. (2025). Maneuvering coefficient estimation from frequency-
        dependent added mass and damping: A power-based approach. Ocean Engineering,
        341, 122494. https://doi.org/10.1016/j.oceaneng.2025.122494

    Original author: Thor I. Fossen
    Date:      2024-03-25
    Revisions:
      2024-07-10: Replaced Euler integration with RK4.
      2026-12-04: Use supply.mat from MSS-Capytaine.  Set the fixed stern azimuths
                  for sway authority in the default current and enforce rated RPM
                  in fixed allocation. Add WF position and velocity using motion RAOs.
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


Array = NDArray[np.float64]


def _ship_track(figure: Figure, north: Array, east: Array) -> None:
    """North-East path, with a marker where MATLAB animates a ship."""
    if len(north) > 200:  # the downsampling of animateShip
        step = int(np.floor(len(north) / 200 + 0.5))
        north, east = north[::step], east[::step]
    axes = panel(
        figure,
        1,
        1,
        1,
        xlabel="East",
        ylabel="North",
        title="North-East positions",
    )
    axes.plot(east, north, color=BLUE, linewidth=2)
    axes.scatter(east[-1:], north[-1:], marker="^", s=80, color=BLUE)
    axes.set_aspect("equal", adjustable="datalim")


def animateSIMclarke83(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> FuncAnimation:
    """Replay the path of ``SIMclarke83`` with the ship turning along it.

    With ``basename``, the animation is saved as ``<basename>_anim.gif``.
    ``display`` shows it. Return the Matplotlib animation; keep a reference to
    it for as long as it is shown.
    """
    eta = data["eta"]
    return animateShip(
        eta[:, 0],
        eta[:, 1],
        psi=eta[:, 2],
        time=data["time"],
        title="SIMclarke83",
        basename=basename,
        display=display,
    )


def plotSIMclarke83(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Plot the output of ``SIMclarke83``: path, speed and yaw angle.

    With ``basename``, figure ``n`` is saved at 300 dpi as
    ``<basename>_fig<n>.png``. ``display`` shows the figures. Return the
    figures by their MATLAB figure number. All the plot functions of the
    package take the same arguments and return the same.
    """
    t, eta, nu = data["time"], data["eta"], data["nu"]
    with figures(basename, display) as new:
        _ship_track(new(1, "North-East positions", (7, 7)), eta[:, 0], eta[:, 1])
        figure = new(2, "Ship speed and yaw angle")
        axes = panel(figure, 2, 1, 1, xlabel="Time (s)", title="Ship speed (m/s)")
        axes.plot(t, np.hypot(nu[:, 0], nu[:, 1]), linewidth=2)
        axes = panel(
            figure, 2, 1, 2, xlabel="Time (s)", title=r"Yaw angle $\psi$ (deg)"
        )
        axes.plot(t, np.rad2deg(eta[:, 2]), linewidth=2)
    return new.figures


def plotSIMcontainer(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Compare the nonlinear and linear container ship of ``SIMcontainer``."""
    t, x1, x2 = data["time"], data["x1"], data["x2"]
    names = ("Nonlinear model", "Linear model")
    with figures(basename, display) as new:
        figure = new(1, "Ship position", (7, 7))
        axes = panel(
            figure, 1, 1, 1, xlabel="East", ylabel="North", title="Ship position (m)"
        )
        for x, name, color in ((x1, names[0], RED), (x2, names[1], BLUE)):
            axes.plot(x[:, 4], x[:, 3], color=color, label=name)
        axes.set_aspect("equal", adjustable="datalim")
        legend(axes)

        figure = new(2, "Ship states", (11, 7))
        for index, column, title in (
            (1, 2, "Yaw rate r (deg/s)"),
            (2, 7, r"Roll angle $\phi$ (deg)"),
            (3, 5, r"Yaw angle $\psi$ (deg)"),
            (4, 8, r"Rudder angle $\delta$ (deg)"),
        ):
            axes = panel(figure, 2, 2, index, xlabel="Time (s)", title=title)
            for x, name, color in ((x1, names[0], RED), (x2, names[1], BLUE)):
                axes.plot(t, np.rad2deg(x[:, column]), color=color, label=name)
            legend(axes)
    return new.figures


def _heading_autopilot(
    data: Mapping, basename: str | Path | None, display: bool, name: str
) -> dict[int, Figure]:
    """Yaw rate, yaw angle and rudder angle of a Nomoto model autopilot."""
    t = data["time"]
    with figures(basename, display) as new:
        figure = new(1, name, (11, 7))
        for spec, first, second, labels, title in (
            ((2, 2, 1), "r", "r_d", ("True", "Desired"), "Yaw rate (deg/s)"),
            ((2, 2, 2), "psi", "psi_d", ("True", "Desired"), "Yaw angle (deg)"),
            (
                (2, 2, (3, 4)),
                "delta",
                "delta_c",
                ("True", "Commanded"),
                r"Rudder angle $\delta$ (deg)",
            ),
        ):
            axes = panel(figure, *spec, xlabel="Time (s)", title=title)
            for field, label in zip((first, second), labels, strict=True):
                axes.plot(t, np.rad2deg(data[field]), label=label)
            legend(axes)
    return new.figures


def plotSIMfrigate(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Plot the heading autopilot of ``SIMfrigate``."""
    return _heading_autopilot(data, basename, display, "Frigate")


def plotSIMzeefakkel(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Plot the heading autopilot of ``SIMzeefakkel``."""
    return _heading_autopilot(data, basename, display, "Zeefakkel")


def plotSIMmariner(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Plot the path and the autopilot of ``SIMmariner``."""
    t, x, U0 = data["time"], data["x"], data["U0"]
    u, v = x[:, 0], x[:, 1]
    speed = np.hypot(U0 + u, v)
    course = ssa(x[:, 5] + np.arctan2(v, U0 + u))
    heading = data["ControlFlag"] == 1
    deg = np.rad2deg
    with figures(basename, display) as new:
        figure = new(1, "North-East positions", (8, 8))
        axes = panel(
            figure,
            1,
            1,
            1,
            xlabel="East (m)",
            ylabel="North (m)",
            title="North-East Positions (m)",
        )
        axes.plot(x[:, 4], x[:, 3], color=BLUE, linewidth=2, label="Vessel position")
        if not heading:
            wayPoints = data["wayPoints"]
            straight_lines_and_circles(
                axes, wayPoints[:, 0], wayPoints[:, 1], data["R_switch"]
            )
        axes.set_aspect("equal", adjustable="datalim")
        legend(axes)

        figure = new(2, "Autopilot", (11, 7))
        axes = panel(figure, 2, 2, 1, xlabel="Time (s)")
        if heading:
            axes.set_title("Yaw rate (deg/s)")
            axes.plot(t, deg(data["r_d"]), label="Desired")
            axes.plot(t, deg(x[:, 2]), label="True")
        else:
            axes.set_title("Course rate (deg/s)")
            axes.plot(t, deg(data["omega_chi_hat"]), label="Estimated")
            axes.plot(t, deg(data["omega_chi_d"]), label="Desired")
        legend(axes)

        axes = panel(figure, 2, 2, 2, xlabel="Time (s)", title="Speed (m/s)")
        axes.plot(t, data["U_hat"], label="Estimated")
        axes.plot(t, speed, label="True")
        legend(axes)

        axes = panel(figure, 2, 2, 3, xlabel="Time (s)")
        if heading:
            axes.set_title("Yaw angle (deg)")
            axes.plot(t, deg(data["psi_d"]), label="Desired")
            axes.plot(t, deg(x[:, 5]), label="True")
        else:
            axes.set_title("Course angle (deg)")
            axes.plot(t, deg(data["chi_hat"]), label="Estimated")
            axes.plot(t, deg(course), label="True")
            axes.plot(t, deg(data["chi_d"]), color=BLACK, label="Desired")
        legend(axes)

        axes = panel(figure, 2, 2, 4, xlabel="Time (s)", title="Rudder angle (deg)")
        axes.plot(t, -deg(x[:, 6]), label="Actual")  # the physical angle
        axes.plot(t, deg(data["delta_c"]), label="Commanded")
        legend(axes)
    return new.figures


def animateSIMnavalvessel(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> FuncAnimation:
    """Replay the path of ``SIMnavalvessel`` with the ship turning along it.

    The arguments are those of ``animateSIMclarke83``.
    """
    return animateShip(
        data["position"][:, 0],
        data["position"][:, 1],
        psi=data["x"][:, 5],
        time=data["time"],
        title="SIMnavalvessel",
        basename=basename,
        display=display,
    )


def plotSIMnavalvessel(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Plot the path, speed and heading control of ``SIMnavalvessel``."""
    t, x = data["time"], data["x"]
    with figures(basename, display) as new:
        position = data["position"]
        _ship_track(
            new(1, "North-East positions", (7, 7)), position[:, 0], position[:, 1]
        )
        figure = new(2, "Speed", (9, 4))
        axes = panel(figure, 1, 1, 1, xlabel="Time (s)", title="Speed U (m/s)")
        axes.plot(t, data["U"], color=BLUE, linewidth=2)

        figure = new(3, "Motion and control", (11, 7))
        for index, signal, title in (
            (1, np.rad2deg(x[:, 3]), "Yaw rate r (deg/s)"),
            (2, np.rad2deg(x[:, 4]), r"Roll angle $\phi$ (deg)"),
            (3, np.rad2deg(x[:, 5]), r"Yaw angle $\psi$ (deg)"),
            (4, data["tauN"], "Yaw control moment (Nm)"),
        ):
            axes = panel(figure, 2, 2, index, xlabel="Time (s)", title=title)
            axes.plot(t, signal, color=BLUE, label="Actual" if index == 3 else None)
            if index == 3:
                axes.plot(t, np.rad2deg(data["psi_d"]), color=RED, label="Desired")
                legend(axes)
    return new.figures


def plotSIMnorthernClipper(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Plot the dynamic positioning of ``SIMnorthernClipper``."""
    t, nu, eta = data["time"], data["nu"], data["eta"]
    n, n_c, n_max = data["n"], data["n_c"], data["n_max"]
    with figures(basename, display) as new:
        figure = new(1, "North-East plot", (7, 7))
        axes = panel(
            figure, 1, 1, 1, xlabel="E", ylabel="N", title="North-East plot (m)"
        )
        axes.plot(eta[:, 1], eta[:, 0])
        axes.set_aspect("equal", adjustable="datalim")

        figure = new(2, "Yaw rate and angle")
        axes = panel(figure, 2, 1, 1, xlabel="Time (s)", title="Yaw rate r (deg/s)")
        axes.plot(t, np.rad2deg(nu[:, 2]))
        axes = panel(
            figure, 2, 1, 2, xlabel="Time (s)", title=r"Yaw angle $\psi$ (deg)"
        )
        axes.plot(t, np.rad2deg(eta[:, 2]), label="Actual")
        psi_ref = np.rad2deg(data["psi_ref"])
        axes.plot([0, t[-1]], [psi_ref, psi_ref], label="Setpoint")
        legend(axes)

        figure = new(3, "Thrusters", (11, 10))
        names = ["Bow tunnel thruster"] * 2 + ["Stern tunnel thruster"] * 2
        names += ["Main propeller"] * 2
        for i, name in enumerate(names):
            axes = panel(
                figure, 3, 2, i + 1, xlabel="Time (s)", title=f"{name} n{i + 1} (RPM)"
            )
            axes.plot(t, n_c[:, i], color=RED, label="Commanded")
            axes.plot(t, n[:, i], color=BLUE, label="Actual")
            limit_lines(axes, t, n_max[i], label="Maximum")
            legend(axes)
    return new.figures


def plotSIMtanker(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Plot the path, motion and control inputs of ``SIMtanker``."""
    t, x = data["time"], data["x"]
    with figures(basename, display) as new:
        figure = new(1, "Ship position", (7, 7))
        axes = panel(
            figure, 1, 1, 1, xlabel="East", ylabel="North", title="Ship position (m)"
        )
        axes.plot(x[:, 4], x[:, 3])
        axes.set_aspect("equal", adjustable="datalim")

        figure = new(2, "Ship states and control inputs", (11, 9))
        axes = panel(figure, 3, 2, 1, xlabel="Time (s)", title="Yaw rate r (deg/s)")
        axes.plot(t, np.rad2deg(x[:, 2]))
        axes = panel(figure, 3, 2, 2, xlabel="Time (s)", title="Speed U (m/s)")
        axes.plot(t, data["U"])
        axes = panel(figure, 3, 2, 3, xlabel="Time (s)", title="Heading (deg)")
        axes.plot(t, np.rad2deg(x[:, 5]), label="Measured")
        axes.plot(t, np.rad2deg(data["psi_ref"]), label="Setpoint")
        legend(axes)
        axes = panel(figure, 3, 2, 5, xlabel="Time (s)", title="Rudder angle (deg)")
        axes.plot(t, np.rad2deg(x[:, 6]), label="Actual")
        axes.plot(t, np.rad2deg(data["delta_c"]), label="Command")
        legend(axes)
        axes = panel(figure, 3, 2, 6, xlabel="Time (s)", title="Propeller speed (rpm)")
        axes.plot(t, x[:, 7], label="Actual")
        axes.plot(t, data["n_c"], label="Command")
        legend(axes)
    return new.figures


def plotSIMsemisub(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Plot the positions and Euler angles of ``SIMsemisub``."""
    t, eta = data["time"], data["eta"]
    with figures(basename, display) as new:
        figure = new(1, "Semisub positions", (8, 10))
        axes = panel(
            figure,
            2,
            1,
            1,
            xlabel="East",
            ylabel="North",
            title="Semisub xy-plot (m)",
        )
        axes.plot(eta[:, 1], eta[:, 0])
        axes.set_aspect("equal", adjustable="datalim")
        axes = panel(figure, 2, 1, 2, xlabel="Time (s)", title="Semisub positions (m)")
        axes.plot(t, eta[:, 0], label="x position")
        axes.plot(t, eta[:, 1], label="y position")
        legend(axes)

        figure = new(2, "Semisub Euler angles", (9, 8))
        for i, title in enumerate(
            (
                r"Roll angle $\phi$ (deg)",
                r"Pitch angle $\theta$ (deg)",
                r"Yaw angle $\psi$ (deg)",
            )
        ):
            axes = panel(figure, 3, 1, i + 1, xlabel="Time (s)", title=title)
            axes.plot(t, np.rad2deg(eta[:, 3 + i]))
        psi_d = np.rad2deg(data["psi_d"])
        axes.plot([0, t[-1]], [-psi_d, -psi_d], color=AQUA, label="Setpoints")
        axes.plot([0, t[-1]], [psi_d, psi_d], color=AQUA)
    return new.figures


def plotSIMosv(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Plot the dynamic positioning of ``SIMosv``.

    Solid lines are the total motion, dashed lines the low-frequency motion.
    """
    t, eta, nu, ui = data["time"], data["eta"], data["nu"], data["ui"]
    eta_total, nu_total = data["eta_total"], data["nu_total"]
    n_max, az_max = data["n_max"], np.rad2deg(data["az_max"])

    def motion(axes: Axes, lf: Array, total: Array) -> None:
        axes.plot(t, total, color=BLUE, label="LF + WF")
        axes.plot(t, lf, "--", color=ORANGE, label="LF")

    with figures(basename, display) as new:
        figure = new(2, "Position and attitude", (11, 10))
        axes = panel(
            figure,
            3,
            2,
            1,
            xlabel="East (m)",
            ylabel="North (m)",
            title="CO position (m)",
        )
        axes.plot(eta_total[:, 1], eta_total[:, 0], color=BLUE, label="LF + WF")
        axes.plot(eta[:, 1], eta[:, 0], "--", color=ORANGE, label="LF")
        legend(axes)
        axes = panel(figure, 3, 2, 2, xlabel="Time (s)", title="CO heave (m)")
        motion(axes, eta[:, 2], eta_total[:, 2])
        axes.invert_yaxis()  # heave is positive downwards
        legend(axes)
        for index, dof, title in (
            (3, 3, "Roll angle (deg)"),
            (4, 4, "Pitch angle (deg)"),
            ((5, 6), 5, "Heading angle (deg)"),
        ):
            axes = panel(figure, 3, 2, index, xlabel="Time (s)", title=title)
            motion(
                axes,
                np.rad2deg(ssa(eta[:, dof])),
                np.rad2deg(ssa(eta_total[:, dof])),
            )
            legend(axes)

        figure = new(3, "Velocities", (13, 9))
        axes = panel(figure, 3, 3, (1, 3), xlabel="Time (s)", title="Speed (m/s)")
        motion(
            axes,
            np.hypot(nu[:, 0], nu[:, 1]),
            np.hypot(nu_total[:, 0], nu_total[:, 1]),
        )
        legend(axes)
        linear = ("Surge u (m/s)", "Sway v (m/s)", "Heave w (m/s)")
        angular = ("Roll rate p (deg/s)", "Pitch rate q (deg/s)")
        angular += ("Yaw rate r (deg/s)",)
        for j in range(3):
            axes = panel(figure, 3, 3, 4 + j, title=linear[j])
            motion(axes, nu[:, j], nu_total[:, j])
            if j == 2:  # w is positive downwards
                axes.invert_yaxis()
            axes = panel(figure, 3, 3, 7 + j, xlabel="Time (s)", title=angular[j])
            motion(axes, np.rad2deg(nu[:, 3 + j]), np.rad2deg(nu_total[:, 3 + j]))

        figure = new(4, "Actuators", (10, 10))
        axes = panel(figure, 3, 1, 1, xlabel="Time (s)", title="Bow thrusters (RPM)")
        axes.plot(t, ui[:, 0], color=BLUE, label="$n_1$")
        axes.plot(t, ui[:, 1], color=RED, label="$n_2$")
        limit_lines(axes, t, n_max[0])
        limit_lines(axes, t, n_max[1])
        legend(axes)
        axes = panel(
            figure,
            3,
            1,
            2,
            xlabel="Time (s)",
            title="Stern azimuth thrusters (RPM)",
        )
        axes.plot(t, ui[:, 2], color=BLUE, label="$n_3$")
        axes.plot(t, ui[:, 3], color=RED, label="$n_4$")
        limit_lines(axes, t, n_max[2], BLUE, "--")
        limit_lines(axes, t, n_max[3], RED, "--")
        legend(axes)
        axes = panel(figure, 3, 1, 3, xlabel="Time (s)", title="Azimuth angles (deg)")
        axes.plot(t, np.rad2deg(ui[:, 4]), color=BLUE, label=r"$\alpha_1$")
        axes.plot(t, np.rad2deg(ui[:, 5]), color=RED, label=r"$\alpha_2$")
        limit_lines(axes, t, az_max)
        legend(axes)
    return new.figures


# Starting values of the command line, where they differ from the
# defaults of the functions
SETTINGS = {
    "SIMmariner": {"ControlFlag": 2},  # path following
}


if __name__ == "__main__":
    raise SystemExit(run_module(__name__))
