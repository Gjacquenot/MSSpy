"""Closed-loop AUV simulations, ported from the MSS ``CRAFT/AUV/SIM*.m`` scripts.

Each function runs the loop of the script with the same name and returns a
dictionary of time histories, with one row per sample and angles in radians.
The menus of MATLAB become arguments. The
figures of ``SIMname`` are drawn by ``plotSIMname``, in this module.

The noise, the waves and the ocean currents are drawn from ``rng``; pass a
generator for repeatable results. The scripts that call ``rng(1)`` use a
generator seeded with 1 by default.
"""

from collections.abc import Mapping
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import expm

from .._simulation import RandomSource, records, time_vector
from ..gnc.control import integralSMCheading
from ..gnc.guidance import ALOS3D, ALOSpsi, Waypoints
from ..gnc.reference_models import LOSobserver, refModel
from ..gnc.utils import rangeCheck, sat
from ..hydro.vessels import loadVessel
from ..library.currents import oceanCurrents
from ..library.kinematics import Hmtrx, Rquat, Rzyx, Tquat, euler2q, q2euler, ssa
from ..library.numerical_methods import invQR, rk4
from ..library.plotting import (
    BLUE,
    GREEN,
    RED,
    Figure,
    Figures,
    figures,
    legend,
    panel,
    sea_state,
    stack,
    wave_spectrum,
)
from ..library.wave_response import waveDriftRAO, waveForceRAO, waveInitialization
from . import run_module
from .auv import DSRV, lauvMarie, npsauv, remus100

Array = NDArray[np.float64]

_WAVES = {
    "spectrumType": "JONSWAP",
    "spreadingFlag": True,
    "numFreqIntervals": 100,
    "numDirections": 24,
}


def _current_process(Vc: float, betaVc: float, vD_c: float, name: str) -> tuple:
    """Return ``(current, parameters)`` of the stochastic ocean current."""
    speed = np.hypot(Vc, vD_c)
    gammaVc = np.arctan2(vD_c, Vc)
    parameters = {
        "h": 1.0,
        "mean": [speed, betaVc, gammaVc],
        "T": [100, 200, 200],
        "sigma": [0.014 * speed, np.deg2rad(0.5), np.deg2rad(0.1)],
        "min": [
            0.5 * speed,
            betaVc - np.deg2rad(20),
            max(-np.pi / 2, gammaVc - np.deg2rad(15)),
        ],
        "max": [
            1.5 * speed,
            betaVc + np.deg2rad(20),
            min(np.pi / 2, gammaVc + np.deg2rad(15)),
        ],
        "id": name,
    }
    return (speed, betaVc, gammaVc), parameters


def _horizontal_current(R: np.ndarray, nu_c: np.ndarray) -> tuple:
    """Return ``(Vc, betaVc, vD_c)`` of the current velocity ``nu_c`` in BODY."""
    v_c_n = R @ nu_c[:3]
    return np.hypot(v_c_n[0], v_c_n[1]), np.arctan2(v_c_n[1], v_c_n[0]), v_c_n[2]


def SIMdsrv(T_final: float = 1000, *, rng: RandomSource | None = None) -> dict:
    """Depth control of the DSRV, with a step from 10 to 200 m after 300 s.

    Fields: ``time``, ``x = [w, q, x, z, theta]``, ``delta_s``, ``theta_d`` and
    ``z_d``.

    Parameters
    ----------
    T_final
        Simulated time (s).

    MATLAB documentation
    --------------------
    From ``CRAFT/AUV/SIMdsrv.m``:

    This script simulates the Naval Postgraduate School's Deep Submergence Rescue
    vehicle (DSRV) under depth-changing maneuvers. The depth autopilot is
    designed using successive-loop closure and PID methods.

    Dependencies:
      DSRV.m    - DSRV dynamics

    Original author: Thor I. Fossen
    Date:       2024-04-20
    Revisions:
      2024-04-19: Enhanced compatibility with GNU Octave.
      2024-07-10: Improved numerical accuracy by replacing Euler's method with RK4
    """
    rng = np.random.default_rng() if rng is None else rng
    h = 0.05
    z_d, z_step = 0.0, 200
    z_int = theta_int = 0.0
    T_delta = 0.1
    delta_max = np.deg2rad(30)

    wnz = 1 * 0.01  # desired natural frequency in heave
    Kp_z, T_z = 0.01, 100
    Kp_theta, Ki_theta = 1.0, 0.1

    x = np.zeros(5)
    delta_s = 0.0
    data = records(time_vector(T_final, h), x=5, delta_s=1, theta_d=1, z_d=1)
    for i, t in enumerate(data["time"]):
        _, _, z, theta = (x[j] + 0.001 * rng.standard_normal() for j in (0, 1, 3, 4))

        z_ref = z_step if t > 300 else 10
        z_d = np.exp(-h * wnz) * z_d + (1 - np.exp(-h * wnz)) * z_ref

        theta_d = Kp_z * ((z - z_d) + (1 / T_z) * z_int)
        delta_PID = -Kp_theta * ssa(theta - theta_d) - Ki_theta * theta_int
        delta_c = sat(-delta_PID, delta_max)

        data["x"][i] = x
        data["delta_s"][i] = delta_s
        data["theta_d"][i] = theta_d
        data["z_d"][i] = z_d

        x = rk4(lambda x, u: DSRV(x, u)[0], h, x, delta_s)
        delta_s = delta_s + h * (delta_c - delta_s) / T_delta
        z_int = z_int + h * (z - z_d)
        theta_int = theta_int + h * ssa(theta - theta_d)
    return data


def SIMnpsauv(
    T_final: float = 1500, ControlFlag: int = 1, *, rng: RandomSource | None = None
) -> dict:
    """Simulate the Naval Postgraduate School AUV in a stochastic ocean current.

    Fields: ``time``, ``z_d``, ``theta_d``, ``psi_d``, ``r_d``,
    ``u_com``, ``x`` (see ``npsauv``), ``Vc``, ``betaVc``, ``vD_c``,
    ``alos = [y_e, z_e, alpha_c_hat, beta_c_hat]`` and ``current`` (in BODY),
    and for the plots ``ControlFlag`` and the waypoints ``wpt``.

    Parameters
    ----------
    T_final
        Simulated time (s).
    ControlFlag
        Control law:
        1: depth and heading autopilots
        2: 3-D ALOS path following of the waypoints

    MATLAB documentation
    --------------------
    From ``CRAFT/AUV/SIMnpsauv.m``:

    This script simulates the Naval Postgraduate School (NPS) Autonomous
    Underwater Vehicle (AUV), length 5.3 m, under depth and heading control
    while exposed to ocean currents. It supports control strategies such as
    MIMO PID pole-placement control and Adaptive Line-of-Sight (ALOS)
    guidance for 3-D path following.

    The simulation covers:
      1. MIMO PID pole placement for pitch and yaw control (autopilots).
      2. Adaptive Line-of-Sight (ALOS) control for path following using
         straight lines and waypoint switching.

    Dependencies:
      npsauv.m              - Dynamics of the NPS AUV
      oceanCurrents.m       - Bounded stochastic ocean-current model
      refModel.m            - Reference model for autopilot systems
      ALOS.m                - ALOS guidance algorithm for path following
      LOSobserver.m         - Observer for LOS guidance
      ssa.m                 - Angle wrapping

    References:
      E. M. Coates and T. I. Fossen (2025). A Spherical Amplitude-Phase Formulation
          for 3-D Adaptive Line-of-Sight (ALOS) Guidance with USGES Stability
          Guarantees, Automatica, Submitted.
      T. I. Fossen & P. Aguiar (2024). A Uniform Semiglobal Exponential
         Stable Adaptive Line-of-Sight (ALOS) Guidance Law for 3-D Path
         Following. Automatica, 163, 111556.
         https://doi.org/10.1016/j.automatica.2024.111556
      A. J. Healey and Lienard, D. (1993). Multivariable Sliding Mode Control
        for Autonomous Diving and Steering of Unmanned Underwater Vehicles,
        IEEE Journal of Ocean Engineering 18(3):327-339.

    Original author: Thor I. Fossen
    Date: 2024-06-05
    Revisions:
      2024-07-10: Improved numerical accuracy by replacing Euler's method with RK4.
      2025-05-13: Crab angle plots based on spherical representation (Coates and
                  Fossen 2025).
      2025-10-06: Redesigned the depth controller using outer-loop gradient
                  descent (inversion-free backstepping with exact sin(theta) term)
      2026-11-02: Use bounded Gauss-Markov currents from oceanCurrents, retaining
                  RK4 integration and using BODY current components in diagnostics.
      2026-11-03: Apply the desired turn-rate limit to the ALOS observer state.
      2026-11-03: Use pitch- and yaw-rate errors in the PID derivative terms.
    """
    if ControlFlag not in (1, 2):
        raise ValueError("ControlFlag must be 1 or 2")
    rng = np.random.default_rng() if rng is None else rng
    h = 0.05
    wpt = Waypoints(
        x=[0, 50, 100, 0, 100, 200, 400],
        y=[0, 200, 600, 950, 1300, 1800, 2200],
        z=[0, 10, 100, 200, 200, 200, 150],
    )
    psi = np.arctan2(wpt.y[1] - wpt.y[0], wpt.x[1] - wpt.x[0])
    U = 1
    theta_d = q_d = r_d = a_d = 0.0
    psi_d = psi

    current, current_parameters = _current_process(
        0.3, np.deg2rad(20), 0.1, "SIMnpsauv"
    )

    n, n_d = 1000.0, 1300
    x = np.zeros(17)
    x[0], x[11], x[16] = U, psi, n

    _, _, M, B_delta = npsauv()
    W = np.diag([5, 5, 1, 1])
    B_pseudo = invQR(W) @ B_delta.T @ invQR(B_delta @ invQR(W) @ B_delta.T)

    psi_step, z_step = np.deg2rad(-40), 30
    z_int = theta_int = psi_int = 0.0
    z_d = 0.0
    wn_d_z, Kp_z, T_z, k_grad = 0.02, 0.1, 100, 0.1
    zeta_d_psi, wn_d_psi, r_max = 1.0, 0.05, np.deg2rad(10.0)

    Omega_n = np.array([0.6, 1.0])  # pitch and yaw
    Zeta = np.array([0.8, 0.8])
    M_control = np.array([M[4, 4], M[5, 5]])
    Kp = M_control * Omega_n**2
    Kd = M_control * (2 * Zeta * Omega_n)
    Ki = (1 / 10) * Kp * Omega_n

    Delta_h = Delta_v = 20
    gamma_h = gamma_v = 0.001
    M_theta, R_switch, K_f = np.deg2rad(20), 5, 0.4

    currents, guidance = oceanCurrents(rng), ALOS3D()
    data = records(
        time_vector(T_final, h),
        z_d=1,
        theta_d=1,
        psi_d=1,
        r_d=1,
        u_com=5,
        x=17,
        Vc=1,
        betaVc=1,
        vD_c=1,
        alos=4,
        current=3,
    )
    for i, t in enumerate(data["time"]):
        u, _, w, _, q, r = x[:6]
        xn, yn, zn, phi, theta, psi = x[6:12]
        n = x[16]

        nu_c, _ = currents(
            *current, x[9:12], x[3:6], "stochastic", current_parameters, t
        )
        Vc, betaVc, vD_c = _horizontal_current(Rzyx(phi, theta, psi), nu_c)
        data["current"][i] = nu_c[:3]

        if ControlFlag == 1:
            z_ref = z_step if t > 200 else 10
            sigma = (
                -u * np.sin(theta)
                + w * np.cos(theta)
                + Kp_z * ((zn - z_d) + (1 / T_z) * z_int)
            )
            if abs(w / u) > 0.176:
                gradJ = -(u * np.cos(theta) + w * np.sin(theta))
            else:
                gradJ = -np.sign(u)
            theta_d = theta_d - h * k_grad * gradJ * sigma
            z_d = np.exp(-h * wn_d_z) * z_d + (1 - np.exp(-h * wn_d_z)) * z_ref
            psi_ref = psi_step if t > 200 else 0.0
            psi_d, r_d, a_d = refModel(
                psi_d, r_d, a_d, psi_ref, r_max, zeta_d_psi, wn_d_psi, h, True
            )
        else:
            psi_ref, theta_ref, *errors = guidance(
                xn,
                yn,
                zn,
                Delta_h,
                Delta_v,
                gamma_h,
                gamma_v,
                M_theta,
                h,
                R_switch,
                wpt,
            )
            theta_d, q_d = LOSobserver(theta_d, q_d, theta_ref, h, K_f)
            psi_d, r_d = LOSobserver(psi_d, r_d, psi_ref, h, K_f)
            r_d = sat(r_d, r_max)
            data["alos"][i] = errors

        tau5 = -Kp[0] * ssa(theta - theta_d) - Kd[0] * (q - q_d) - Ki[0] * theta_int
        tau6 = -Kp[1] * ssa(psi - psi_d) - Kd[1] * (r - r_d) - Ki[1] * psi_int
        if n < n_d:
            n = n + 1
        u_com = np.append((1 / u**2) * B_pseudo @ [tau5, tau6], n)
        u_com = sat(u_com, [*[np.deg2rad(20)] * 4, 1500])

        for name, value in (
            ("z_d", z_d),
            ("theta_d", theta_d),
            ("psi_d", psi_d),
            ("r_d", r_d),
            ("u_com", u_com),
            ("x", x),
            ("Vc", Vc),
            ("betaVc", betaVc),
            ("vD_c", vD_c),
        ):
            data[name][i] = value

        x = rk4(lambda x, *a: npsauv(x, *a)[0], h, x, u_com, Vc, betaVc, vD_c)
        z_int = z_int + h * (zn - z_d)
        theta_int = theta_int + h * ssa(theta - theta_d)
        psi_int = psi_int + h * ssa(psi - psi_d)
    data.update(ControlFlag=ControlFlag, wpt=wpt)
    return data


def _remus100_with_waves(
    x: Array, ui: Array, Vc: float, betaVc: float, vD_c: float, tau_wave: Array
) -> Array:
    """Add the wave loads at CO through the mass matrix of the REMUS 100."""
    xdot, _, M = remus100(x, ui, Vc, betaVc, vD_c)
    xdot[:6] = xdot[:6] + np.linalg.solve(M, tau_wave)
    return xdot


def SIMremus100(
    T_final: float = 1400,
    ControlFlag: int = 4,
    KinematicsFlag: int = 2,
    Hs: float = 1.0,
    w0: float = 1.5,
    beta_wave: float = np.deg2rad(140),
    Vc: float = 0.5,
    betaVc: float = np.deg2rad(30),
    vD_c: float = 0.1,
    currentModel: str = "stochastic",
    *,
    rng: RandomSource | None = None,
) -> dict:
    """Simulate the REMUS 100 AUV in waves and ocean currents.

    Fields: ``time``, ``z_d``, ``theta_d``, ``psi_d``, ``r_d``, ``Vc``,
    ``betaVc``, ``vD_c``, ``ui``, ``x``, ``alos = [y_e, z_e, alpha_c_hat,
    beta_c_hat]``, ``current`` (in BODY) and, with waves, ``tau_wave1``,
    ``tau_wave2`` and ``waveElevation``. For the plots: ``ControlFlag``,
    ``KinematicsFlag``, ``Hs``, ``w0`` and the waypoints ``wpt``.

    Parameters
    ----------
    T_final
        Simulated time (s).
    ControlFlag
        Control law:
        1: depth control and PID heading autopilot
        2: depth control and sliding mode heading autopilot
        3: depth control and 2.5-D ALOS path following
        4: 3-D ALOS path following
    KinematicsFlag
        Attitude representation:
        1: Euler angles
        2: unit quaternions
    Hs
        Significant wave height (m). 0: calm water.
    w0
        Peak frequency of the JONSWAP wave spectrum (rad/s).
        Best with 1.25 <= w0 * sqrt(Hs) <= 1.75.
    beta_wave
        Direction the waves travel towards, from North (rad).
    Vc
        Horizontal speed of the ocean current (m/s).
    betaVc
        Direction the current flows towards, from North (rad).
    vD_c
        Vertical speed of the ocean current, positive down (m/s).
    currentModel
        stochastic: the current varies randomly around Vc, betaVc and vD_c
        constant: the current keeps these values

    MATLAB documentation
    --------------------
    From ``CRAFT/AUV/SIMremus100.m``:

    This script simulates the Remus 100 Autonomous Underwater Vehicle (AUV)
    under depth and heading control in ocean currents and directional waves.
    It supports Euler angle and unit quaternion kinematics and features
    advanced control strategies including PID pole-placement, integral sliding
    mode control for heading, and Adaptive Line-of-Sight (ALOS) guidance for 2.5-D
    and 3-D path following. For 2.5-D path following the desired pitch angle is
    computed using a gradient-based outer-loop depth control law (gradient descent
    on the depth tracking error).

    Wave excitation and diagonal mean drift are evaluated at the Capytaine
    reference CG every 0.1 s and transferred to the hull origin CO. The
    deep-water attenuation scales first-order loads by exp(-k*Delta_d) and
    mean drift by exp(-2*k*Delta_d), with Delta_d measured below the RAO depth.
    The analytical REMUS mass matrix maps the resulting loads to acceleration.

    Dependencies:
      remus100.m            - Dynamics of the Remus 100 AUV
      oceanCurrents.m       - Steady and bounded stochastic ocean currents
      waveInitialization.m  - Directional spectrum and RAO setup
      waveForceRAO.m        - First-order wave forces and elevation
      waveDriftRAO.m        - Second-order mean wave-drift loads
      integralSMCheading.m  - Integral sliding mode control for heading
      refModel.m            - Reference model for autopilot systems
      ALOSpsi.m             - 2-D ALOS guidance algorithm for path following
      ALOS3D.m              - 3-D ALOS guidance algorithm for path following
      LOSobserver.m         - Observer for LOS guidance
      q2euler.m, ssa.m      - Utilities for quaternion to Euler conversion
                              and angle wrapping
      displayVehicleData    - Display the vehicle data and an image of the vehicle

    References:
      E. M. Coates and T. I. Fossen (2026). A Spherical Amplitude-Phase Formulation
          for 3-D Adaptive Line-of-Sight (ALOS) Guidance with USGES Stability
          Guarantees, Automatica 194, 113149S.
      T. I. Fossen & P. Aguiar (2024). A Uniform Semiglobal Exponential
         Stable Adaptive Line-of-Sight (ALOS) Guidance Law for 3-D Path
         Following. Automatica, 163, 111556.
         https://doi.org/10.1016/j.automatica.2024.111556

    Original author: Thor I. Fossen
    Date: 2021-06-28
    Revisions:
      2022-02-01: Autopilots redesign.
      2022-05-06: Tuning update for remus100 dynamics.
      2022-05-08: Support for quaternion kinematics.
      2024-04-02: Simulation options for 3-D ALOS (Fossen and Aguiar 2024).
      2024-04-21: Extended compatibility with GNU Octave.
      2024-06-07: Included display of vehicle data using displayVehicleData.m.
      2024-07-10: Improved numerical accuracy by replacing Euler's method
                  with RK4 for the Euler angle representation.
      2025-04-25: Improved logic and minor updates.
      2025-05-13: Crab angle plots based on spherical amplitude-phase
                  representation (Coates and Fossen 2025).
      2025-10-06: Redesigned the depth controller using outer-loop gradient descent.
      2025-12-07: Added control method for gradient-based depth control and 2.5-D ALOS.
      2026-11-02: The depth reference model of control method 3 has its own
                  acceleration state a_d_z. The propeller speed ramp
                  stops at n_d instead of alternating around it (E. Krizman).
      2026-11-02: Use bounded Gauss-Markov currents from oceanCurrents.
                  Use BODY current components for AoA and sideslip diagnostics.
      2026-11-03: Use the pitch-rate error q - q_d in PID derivative feedback.
      2026-11-12: Add depth anti-windup at the pitch limit and use a third-order
                  depth reference model with vertical-velocity feedforward in
                  control methods 1 and 2 (E. Krizman).
      2026-11-12: Control method 3 uses the same depth reference propagation,
                  vertical-velocity feedforward and anti-windup as methods 1 a
                  and 2 (E. Krizman).
      2026-11-13: Reduce the heading observer gain K_f_psi in methods 3 and 4 to
                  soften rudder transients at waypoint switches.
      2026-12-25: Add wave and current GUI settings and depth-attenuated
                  Capytaine excitation and mean drift at the hull origin.
    """
    if ControlFlag not in (1, 2, 3, 4):
        raise ValueError("ControlFlag must be 1, 2, 3 or 4")
    if KinematicsFlag not in (1, 2):
        raise ValueError("KinematicsFlag must be 1 or 2")
    rng = np.random.default_rng(1) if rng is None else rng
    h = 0.05
    RAO_update_period = 0.1

    waveModel = None
    initialDepth = 0.0
    if Hs > 0:
        vessel = loadVessel("remus100.mat")
        H_wave = Hmtrx(vessel["r_bG"])
        initialDepth = float(vessel["main"]["submergenceDepth"])
        environment = {"Hs": Hs, "w0": w0, "beta_wave": beta_wave} | _WAVES
        environment, waveModel = waveInitialization(vessel, environment, rng=rng)

    wpt = Waypoints(
        x=[0, -20, -100, 0, 200, 200, 400],
        y=[0, 200, 600, 950, 1300, 1800, 2200],
        z=[initialDepth, 10, 100, 100, 50, 50, 50],
    )
    zn = initialDepth
    psi = np.arctan2(wpt.y[1] - wpt.y[0], wpt.x[1] - wpt.x[0])
    U = 1
    theta_d = q_d = r_d = a_d = 0.0
    psi_d = psi

    attitude = [0, 0, psi] if KinematicsFlag == 1 else euler2q(0, 0, psi)
    x = np.concatenate(([U, 0, 0, 0, 0, 0, 0, 0, zn], attitude))

    current, current_parameters = _current_process(Vc, betaVc, vD_c, "SIMremus100")

    n_max, n_rate = 1525, 0.1
    n_p, n_d = 1000.0, 1300
    delta_max, z_max = np.deg2rad(20), 100
    psi_step, z_step = np.deg2rad(-60), 30
    z_int = theta_int = psi_int = 0.0
    z_d, zdot_d, a_d_z = zn, 0.0, 0.0
    Kp_z, T_z, k_grad = 0.1, 100, 0.1

    Mauv = remus100()[2]
    w_theta = 0.8
    Kp_theta = Mauv[4, 4] * w_theta**2
    Kd_theta = Mauv[4, 4] * 2 * 0.8 * w_theta
    Ki_theta = Kp_theta * w_theta / 10
    wn_d_z, w_max, theta_max = 0.05, 3.0, np.deg2rad(30.0)

    K_yaw, T_yaw = 5 / 20, 1
    zeta_d_psi, wn_d_psi, r_max = 1.0, 0.1, np.deg2rad(5.0)
    lambda_, phi_b = 0.1, 0.1
    K_d, K_sigma = (0.5, 0) if ControlFlag == 1 else (0, 0.05)

    Delta_h = Delta_v = 20
    gamma_h = gamma_v = 0.001
    M_theta, R_switch = np.deg2rad(20), 5
    K_f_psi, K_f_theta = 0.2, 0.5

    rangeCheck(n_d, 0, n_max)
    rangeCheck(z_step, 0, z_max)
    rangeCheck(U, 0, 5)

    currents, smc = oceanCurrents(rng), integralSMCheading()
    alos2D, alos3D = ALOSpsi(), ALOS3D()
    waves = {"tau_wave1": 6, "tau_wave2": 6, "waveElevation": 1}
    data = records(
        time_vector(T_final, h),
        z_d=1,
        theta_d=1,
        psi_d=1,
        r_d=1,
        Vc=1,
        betaVc=1,
        vD_c=1,
        ui=3,
        x=x.size,
        alos=4,
        current=3,
        **(waves if waveModel is not None else {}),
    )
    tau_wave = np.zeros(6)
    nextRAOtime = 0.0
    for i, t in enumerate(data["time"]):
        u, v, w, _, q, r = x[:6]
        xn, yn, zn = x[6:9]
        if KinematicsFlag == 1:
            phi, theta, psi = x[9:12]
            R = Rzyx(phi, theta, psi)
        else:
            phi, theta, psi = q2euler(x[9:13])
            R = Rquat(x[9:13])

        nu_c, _ = currents(
            *current,
            x[9:],
            x[3:6],
            currentModel,
            current_parameters,
            t,
        )
        Vc, betaVc, vD_c = _horizontal_current(R, nu_c)
        data["current"][i] = nu_c[:3]

        if ControlFlag in (1, 2):
            z_ref, psi_ref = (z_step, psi_step) if t > 200 else (10, 0.0)
            delta_s = (
                -Kp_theta * ssa(theta - theta_d)
                - Kd_theta * (q - q_d)
                - Ki_theta * theta_int
            )
            delta_s = sat(delta_s, delta_max)
            sigma = (
                -u * np.sin(theta)
                + w * np.cos(theta)
                - zdot_d
                + Kp_z * ((zn - z_d) + z_int / T_z)
            )
            if abs(w / u) > 0.176:
                gradJ = -(u * np.cos(theta) + w * np.sin(theta))
            else:
                gradJ = -np.sign(u)
            theta_d = sat(theta_d - h * k_grad * gradJ * sigma, theta_max)
            delta_r = smc(
                psi,
                r,
                psi_d,
                r_d,
                a_d,
                K_d,
                K_sigma,
                lambda_,
                phi_b,
                K_yaw,
                T_yaw,
                h,
            )
            delta_r = sat(delta_r, delta_max)
            psi_d, r_d, a_d = refModel(
                psi_d, r_d, a_d, psi_ref, r_max, zeta_d_psi, wn_d_psi, h, True
            )
        elif ControlFlag == 3:
            delta_s = (
                -Kp_theta * ssa(theta - theta_d)
                - Kd_theta * (q - q_d)
                - Ki_theta * theta_int
            )
            delta_s = sat(delta_s, delta_max)
            delta_r = smc(
                psi, r, psi_d, r_d, a_d, K_d, K_sigma, 1, phi_b, K_yaw, T_yaw, h
            )
            delta_r = sat(delta_r, delta_max)
            psi_ref, _, _, k_active = alos2D(xn, yn, Delta_h, gamma_h, h, R_switch, wpt)
            z_ref = wpt.z[k_active]
            sigma = (
                -u * np.sin(theta)
                + w * np.cos(theta)
                - zdot_d
                + Kp_z * ((zn - z_d) + (1 / T_z) * z_int)
            )
            gradJ = -(u * np.cos(theta) + w * np.sin(theta))
            theta_d = sat(theta_d - h * k_grad * gradJ * sigma, theta_max)
            psi_d, r_d = LOSobserver(psi_d, r_d, psi_ref, h, K_f_psi)
            r_d = sat(r_d, r_max)
        else:
            delta_r = smc(
                psi, r, psi_d, r_d, a_d, K_d, K_sigma, 1, phi_b, K_yaw, T_yaw, h
            )
            delta_r = sat(delta_r, delta_max)
            delta_s = (
                -Kp_theta * ssa(theta - theta_d)
                - Kd_theta * (q - q_d)
                - Ki_theta * theta_int
            )
            delta_s = sat(delta_s, delta_max)
            psi_ref, theta_ref, *errors = alos3D(
                xn,
                yn,
                zn,
                Delta_h,
                Delta_v,
                gamma_h,
                gamma_v,
                M_theta,
                h,
                R_switch,
                wpt,
            )
            theta_d, q_d = LOSobserver(theta_d, q_d, theta_ref, h, K_f_theta)
            psi_d, r_d = LOSobserver(psi_d, r_d, psi_ref, h, K_f_psi)
            r_d = sat(r_d, r_max)
            data["alos"][i] = errors

        n_p = sat(n_p + sat(n_d - n_p, n_rate), n_max)
        ui = np.array([delta_r, -delta_s, n_p])
        for name, value in (
            ("z_d", z_d),
            ("theta_d", theta_d),
            ("psi_d", psi_d),
            ("r_d", r_d),
            ("Vc", Vc),
            ("betaVc", betaVc),
            ("vD_c", vD_c),
            ("ui", ui),
            ("x", x),
        ):
            data[name][i] = value

        if waveModel is not None:
            updateTime = t + 10 * np.spacing(max(1, t))
            if updateTime >= nextRAOtime:
                tau_wave1_CG, waveElevation, waveModel = waveForceRAO(
                    t,
                    waveModel,
                    np.hypot(u, v),
                    psi,
                    environment["beta_wave"],
                    zn,
                )
                tau_wave2_CG, waveModel = waveDriftRAO(
                    waveModel, psi, environment["beta_wave"], zn
                )
                tau_wave1 = H_wave.T @ tau_wave1_CG
                tau_wave2 = H_wave.T @ tau_wave2_CG
                tau_wave = tau_wave1 + tau_wave2
                nextRAOtime = (
                    np.floor(updateTime / RAO_update_period) + 1
                ) * RAO_update_period
            data["tau_wave1"][i] = tau_wave1
            data["tau_wave2"][i] = tau_wave2
            data["waveElevation"][i] = waveElevation

        if KinematicsFlag == 1:
            x = rk4(_remus100_with_waves, h, x, ui, Vc, betaVc, vD_c, tau_wave)
        else:
            xdot = _remus100_with_waves(x, ui, Vc, betaVc, vD_c, tau_wave)
            quat = x[9:13].copy()
            x = x.copy()
            x[:6] = x[:6] + h * xdot[:6]
            x[6:9] = x[6:9] + h * Rquat(quat) @ x[:3]
            quat = expm(Tquat(x[3:6]) * h) @ quat
            x[9:13] = quat / np.linalg.norm(quat)

        e_z = zn - z_d
        if (
            ControlFlag == 4
            or abs(theta_d) < theta_max
            or np.sign(e_z) != np.sign(theta_d)
        ):
            z_int = z_int + h * e_z
        theta_int = theta_int + h * ssa(theta - theta_d)
        psi_int = psi_int + h * ssa(psi - psi_d)
        if ControlFlag <= 3:
            z_d, zdot_d, a_d_z = refModel(
                z_d, zdot_d, a_d_z, z_ref, w_max, 1.0, wn_d_z, h, False
            )
    data.update(
        ControlFlag=ControlFlag,
        KinematicsFlag=KinematicsFlag,
        Hs=Hs,
        w0=w0,
        wpt=wpt,
    )
    return data


def SIMlauvMarie(
    T_final: float = 1000,
    ControlFlag: int = 1,
    Hs: float = 0.3,
    w0: float = 2.7,
    beta_wave: float = np.deg2rad(140),
    Vc: float = 0.3,
    betaVc: float = np.deg2rad(20),
    vD_c: float = 0.1,
    *,
    rng: RandomSource | None = None,
) -> dict:
    """Simulate the LAUV Marie in waves and a stochastic ocean current.

    Fields: ``time``, ``z_d``, ``theta_d``, ``psi_d``, ``r_d``,
    ``tau``, ``x = [nu, eta]``, ``Vc``, ``betaVc``, ``vD_c``, ``tau_wave1``,
    ``tau_wave2``, ``waveElevation``, ``alos = [y_e, z_e, alpha_c_hat,
    beta_c_hat]`` and ``current`` (in BODY), and for the plots ``ControlFlag``,
    the waypoints ``wpt`` and the wave ``environment``.

    Parameters
    ----------
    T_final
        Simulated time (s).
    ControlFlag
        Control law:
        1: depth and heading autopilots
        2: 3-D ALOS path following of the waypoints
    Hs
        Significant wave height (m), more than 0.
    w0
        Peak frequency of the JONSWAP wave spectrum (rad/s).
        Best with 1.25 <= w0 * sqrt(Hs) <= 1.75.
    beta_wave
        Direction the waves travel towards, from North (rad).
    Vc
        Mean horizontal speed of the ocean current (m/s).
        The current varies randomly around its mean.
    betaVc
        Mean direction the current flows towards, from North (rad).
    vD_c
        Mean vertical speed of the ocean current, positive down (m/s).

    MATLAB documentation
    --------------------
    From ``CRAFT/AUV/SIMlauvMarie.m``:

    SIMlauvMarie simulates LAUV Marie at NTNU with depth/heading or ALOS control.
    The 2.15 m LAUV is simulated under depth and heading control while exposed
    to ocean currents and directional waves. It supports MIMO PID pole-placement
    control and Adaptive Line-of-Sight (ALOS) guidance for 3-D path following.
    First-order wave-induced forces are attenuated with vehicle depth and are
    typically negligible below about 20 m for the default sea state. The
    attenuation is frequency dependent, so very long waves can penetrate more
    deeply. Second-order mean drift is attenuated with the square of the same
    incident-wave amplitude factor because the drift load scales with A^2.
    waveForceRAO accumulates signed encounter phase during changes in speed
    and heading, consistent with Fossen (2027), Chapter 10.
    The vehicle dynamics use a unified seakeeping-maneuvering model based on
    MSS-Capytaine hydrodynamic data. The power-based constant hydrodynamic model
    is augmented with nonlinear damping, cross-flow drag, and lift-drag terms.

    The simulation covers:
      1. MIMO PID pole placement for pitch and yaw control (autopilots).
      2. Adaptive Line-of-Sight (ALOS) control for path following using
         straight lines and waypoint switching.

    Dependencies:
      lauvMarie.m           - Dynamics of the LAUV Marie
      oceanCurrents.m       - Bounded stochastic ocean-current model
      refModel.m            - Reference model for autopilot systems
      ALOS3D.m              - ALOS guidance algorithm for path following
      LOSobserver.m         - Observer for LOS guidance
      ssa.m                 - Angle wrapping
      displayVehicleData.m  - Display vehicle particulars and photograph
      waveDriftRAO.m        - Second-order mean wave-drift loads

    References:
      E. M. Coates and T. I. Fossen (2026). A Spherical Amplitude-Phase Formulation
          for 3-D Adaptive Line-of-Sight (ALOS) Guidance with USGES Stability
          Guarantees, Automatica 194, 113149S.
      T. I. Fossen & P. Aguiar (2024). A Uniform Semiglobal Exponential
         Stable Adaptive Line-of-Sight (ALOS) Guidance Law for 3-D Path
         Following. Automatica, 163, 111556.
         https://doi.org/10.1016/j.automatica.2024.111556

    Original author: Thor I. Fossen
    Date: 2026-10-14
    Revisions:
      2026-10-26: Accumulate signed encounter phase in waveForceRAO while
                  retaining depth attenuation, consistent with Chapter 10.
      2026-11-02: Use bounded Gauss-Markov currents from oceanCurrents, retaining
                  RK4 integration and using BODY current components in diagnostics.
      2026-11-03: Apply the desired turn-rate limit to the ALOS observer state.
      2026-11-03: Use pitch- and yaw-rate errors in the PID derivative terms.
      2026-11-14: Add second-order mean wave-drift loads.
      2026-11-14: Add desired depth-rate feedforward to the outer-loop
                  gradient residual, consistent with SIMremus100.
    """
    if ControlFlag not in (1, 2):
        raise ValueError("ControlFlag must be 1 or 2")
    if not Hs > 0:
        raise ValueError("Hs must be positive")
    rng = np.random.default_rng(1) if rng is None else rng
    h = 0.05
    wpt = Waypoints(
        x=[0, 50, 100, 0, 100, 200, 400],
        y=[0, 200, 600, 950, 1300, 1800, 2200],
        z=[0, 10, 100, 200, 200, 200, 150],
    )
    psi = np.arctan2(wpt.y[1] - wpt.y[0], wpt.x[1] - wpt.x[0])
    U = 1
    theta_d = q_d = r_d = a_d = 0.0
    psi_d = psi
    x = np.zeros(12)
    x[0], x[11] = U, psi

    current, current_parameters = _current_process(Vc, betaVc, vD_c, "SIMlauvMarie")

    environment = {"Hs": Hs, "w0": w0, "beta_wave": beta_wave} | _WAVES
    RAO_update_period = 0.1
    model = lauvMarie()
    vessel = model(x, np.zeros(6), Vc, betaVc, vD_c, w0)[1]
    environment, waveModel = waveInitialization(vessel, environment, rng=rng)

    psi_step, z_step = np.deg2rad(-40), 30
    z_int = theta_int = psi_int = 0.0
    z_d = zdot_d = 0.0
    wn_d_z, Kp_z, T_z, k_grad = 0.02, 0.1, 100, 0.1
    zeta_d_psi, wn_d_psi, r_max = 1.0, 0.05, np.deg2rad(10.0)

    wn_theta, zeta_theta = (0.8, 1.0) if ControlFlag == 2 else (0.6, 0.8)
    Omega_n = np.array([wn_theta, 1.0])  # pitch and yaw
    Zeta = np.array([zeta_theta, 0.8])
    M_control = np.array([vessel["M"][4, 4], vessel["M"][5, 5]])
    Kp = M_control * Omega_n**2
    Kd = M_control * (2 * Zeta * Omega_n)
    Ki = (1 / 10) * Kp * Omega_n

    Delta_h = Delta_v = 20
    gamma_h = gamma_v = 0.001
    M_theta, R_switch, K_f = np.deg2rad(20), 5, 0.4

    currents, guidance = oceanCurrents(rng), ALOS3D()
    data = records(
        time_vector(T_final, h),
        z_d=1,
        theta_d=1,
        psi_d=1,
        r_d=1,
        tau=6,
        x=12,
        Vc=1,
        betaVc=1,
        vD_c=1,
        tau_wave1=6,
        tau_wave2=6,
        waveElevation=1,
        alos=4,
        current=3,
    )
    nextRAOtime = 0.0
    for i, t in enumerate(data["time"]):
        u, v, w, _, q, r = x[:6]
        xn, yn, zn, phi, theta, psi = x[6:12]

        nu_c, _ = currents(
            *current, x[9:12], x[3:6], "stochastic", current_parameters, t
        )
        Vc, betaVc, vD_c = _horizontal_current(Rzyx(phi, theta, psi), nu_c)
        data["current"][i] = nu_c[:3]

        if ControlFlag == 1:
            z_ref = z_step if t > 200 else 1
            zdot_d = wn_d_z * (z_ref - z_d)
            sigma = (
                -u * np.sin(theta)
                + w * np.cos(theta)
                - zdot_d
                + Kp_z * ((zn - z_d) + (1 / T_z) * z_int)
            )
            if abs(w / u) > 0.176:
                gradJ = -(u * np.cos(theta) + w * np.sin(theta))
            else:
                gradJ = -np.sign(u)
            theta_d = theta_d - h * k_grad * gradJ * sigma
            z_d = np.exp(-h * wn_d_z) * z_d + (1 - np.exp(-h * wn_d_z)) * z_ref
            psi_ref = psi_step if t > 200 else 0.0
            psi_d, r_d, a_d = refModel(
                psi_d, r_d, a_d, psi_ref, r_max, zeta_d_psi, wn_d_psi, h, True
            )
        else:
            psi_ref, theta_ref, *errors = guidance(
                xn,
                yn,
                zn,
                Delta_h,
                Delta_v,
                gamma_h,
                gamma_v,
                M_theta,
                h,
                R_switch,
                wpt,
            )
            theta_d, q_d = LOSobserver(theta_d, q_d, theta_ref, h, K_f)
            psi_d, r_d = LOSobserver(psi_d, r_d, psi_ref, h, K_f)
            r_d = sat(r_d, r_max)
            data["alos"][i] = errors

        tau5 = -Kp[0] * ssa(theta - theta_d) - Kd[0] * (q - q_d) - Ki[0] * theta_int
        tau6 = -Kp[1] * ssa(psi - psi_d) - Kd[1] * (r - r_d) - Ki[1] * psi_int
        tau = np.array([20, 0, 0, 0, tau5, tau6])

        updateTime = t + 10 * np.spacing(max(1, t))
        if updateTime >= nextRAOtime:
            tau_wave1, waveElevation, waveModel = waveForceRAO(
                t, waveModel, np.hypot(u, v), psi, environment["beta_wave"], zn
            )
            tau_wave2, waveModel = waveDriftRAO(
                waveModel, psi, environment["beta_wave"], zn
            )
            nextRAOtime = (
                np.floor(updateTime / RAO_update_period) + 1
            ) * RAO_update_period

        for name, value in (
            ("z_d", z_d),
            ("theta_d", theta_d),
            ("psi_d", psi_d),
            ("r_d", r_d),
            ("tau", tau),
            ("x", x),
            ("Vc", Vc),
            ("betaVc", betaVc),
            ("vD_c", vD_c),
            ("tau_wave1", tau_wave1),
            ("tau_wave2", tau_wave2),
            ("waveElevation", waveElevation),
        ):
            data[name][i] = value

        tau_ext = tau + tau_wave1 + tau_wave2
        x = rk4(lambda x, *a: model(x, *a)[0], h, x, tau_ext, Vc, betaVc, vD_c, w0)
        z_int = z_int + h * (zn - z_d)
        theta_int = theta_int + h * ssa(theta - theta_d)
        psi_int = psi_int + h * ssa(psi - psi_d)
    data.update(ControlFlag=ControlFlag, wpt=wpt, environment=environment)
    return data


Array = NDArray[np.float64]

_DOF = ("Surge (N)", "Sway (N)", "Heave (N)")
_DOF += ("Roll (N m)", "Pitch (N m)", "Yaw (N m)")


def _velocities(new: Figures, t: Array, nu: Array) -> None:
    """Figure 1: the six generalized velocities."""
    signals = [*nu[:, :3].T, *np.rad2deg(nu[:, 3:6]).T]
    names = ["Surge velocity (m/s)", "Sway velocity (m/s)", "Heave velocity (m/s)"]
    names += ["Roll rate (deg/s)", "Pitch rate (deg/s)", "Yaw rate (deg/s)"]
    panels = stack(new(1, "Generalized velocity", (9, 12)), t, signals, names)
    panels[2].invert_yaxis()  # w is positive downwards


def _depth_and_attitude(
    new: Figures,
    t: Array,
    eta: Array,
    data: Mapping,
    depth_title: str,
    show_depth_setpoint: bool,
    style: str,
) -> None:
    """Figure 2: depth and Euler angles with their setpoints."""
    figure = new(2, "Depth and Euler angles", (9, 11))
    axes = panel(figure, 4, 1, 1, xlabel="Time (s)", title=depth_title)
    if show_depth_setpoint:
        axes.plot(t, eta[:, 2], label="True")
        axes.plot(t, data["z_d"], style, label="Desired")
        legend(axes)
    else:  # 3-D ALOS commands the pitch angle directly
        axes.plot(t, eta[:, 2])
    axes.invert_yaxis()  # Down is positive
    axes = panel(figure, 4, 1, 2, xlabel="Time (s)", title="Roll angle (deg)")
    axes.plot(t, np.rad2deg(eta[:, 3]))
    for row, column, field, title in (
        (3, 4, "theta_d", "Pitch angle (deg)"),
        (4, 5, "psi_d", "Yaw angle (deg)"),
    ):
        axes = panel(figure, 4, 1, row, xlabel="Time (s)", title=title)
        axes.plot(t, np.rad2deg(eta[:, column]), label="True")
        axes.plot(t, np.rad2deg(data[field]), style, label="Desired")
        legend(axes)


def _currents(new: Figures, t: Array, nu: Array, current: Array, betaVc: Array) -> None:
    """Figure 4: vehicle and ocean current velocities, and the current direction."""
    figure = new(4, "Ocean currents", (9, 8))
    axes = panel(figure, 3, 1, 1, xlabel="Time (s)")
    axes.plot(
        t, np.hypot(nu[:, 0], nu[:, 1]), label="Vehicle BODY horizontal speed (m/s)"
    )
    axes.plot(
        t,
        np.hypot(current[:, 0], current[:, 1]),
        label="Current BODY horizontal speed (m/s)",
    )
    legend(axes)
    axes = panel(figure, 3, 1, 2, xlabel="Time (s)")
    axes.plot(t, nu[:, 2], label="Vehicle heave velocity (m/s)")
    axes.plot(t, current[:, 2], label="Current BODY heave velocity (m/s)")
    axes.invert_yaxis()
    legend(axes)
    axes = panel(figure, 3, 1, 3, xlabel="Time (s)")
    axes.plot(t, np.rad2deg(betaVc), color=RED, label="Ocean current direction (deg)")
    legend(axes)


def _crab_angles(
    new: Figures, t: Array, nu: Array, eta: Array, current: Array, alos: Array
) -> None:
    """Figure 5: crab angles, angle of attack, sideslip and tracking errors."""
    u, v, w = nu[:, :3].T
    uc, vc, wc = current.T
    phi, theta = eta[:, 3], eta[:, 4]
    U = np.sqrt(u**2 + v**2 + w**2)
    cross = v * np.sin(phi) + w * np.cos(phi)
    argument = (u * np.sin(theta) - cross * np.cos(theta)) / np.maximum(
        U, np.finfo(float).eps
    )
    alpha_c = theta - np.arcsin(np.clip(argument, -1, 1))
    beta_c = np.arctan2(
        v * np.cos(phi) - w * np.sin(phi),
        u * np.cos(theta) + cross * np.sin(theta),
    )
    alpha = np.arctan2(w - wc, u - uc)
    beta = np.arctan2(v - vc, np.hypot(u - uc, w - wc))

    figure = new(5, "Crab angles", (9, 10))
    for row, signals, names, title in (
        (
            1,
            (alpha, alpha_c, alos[:, 2]),
            (
                r"$\alpha$ Angle of attack (AoA)",
                r"$\alpha_c$ Vertical crab angle",
                r"$\alpha_c$ ALOS estimate",
            ),
            "Vertical crab angle and AoA (deg)",
        ),
        (
            2,
            (beta, beta_c, alos[:, 3]),
            (
                r"$\beta$ Sideslip angle (SSA)",
                r"$\beta_c$ Horizontal crab angle",
                r"$\beta_c$ ALOS estimate",
            ),
            "Horizontal crab angle and SSA (deg)",
        ),
    ):
        axes = panel(figure, 3, 1, row, xlabel="Time (s)", title=title)
        for signal, name, color in zip(signals, names, (GREEN, BLUE, RED), strict=True):
            axes.plot(t, np.rad2deg(signal), color=color, label=name)
        legend(axes)
    axes = panel(figure, 3, 1, 3, xlabel="Time (s)", title="Tracking errors (m)")
    axes.plot(t, alos[:, 0], label=r"Cross-track error $y_e^p$")
    axes.plot(t, alos[:, 1], label=r"Vertical-track error $z_e^p$")
    legend(axes)


def _positions_2d(new: Figures, eta: Array, wpt: Waypoints, depth_limit: float) -> None:
    """Figure 6: North-East and Down-East paths with the waypoints."""
    figure = new(6, "2-D positions", (9, 9))
    for row, column, points, label, limit in (
        (1, 0, wpt.x, "North", None),
        (2, 2, wpt.z, "Down", depth_limit),
    ):
        axes = panel(
            figure,
            2,
            1,
            row,
            xlabel="East",
            ylabel=label,
            title=f"{label}-East plot (m)",
        )
        axes.plot(eta[:, 1], eta[:, column], label="Actual path")
        axes.plot(wpt.y, points, "x", color=RED, markersize=10, label="Waypoints")
        if limit is None:  # show at least 0 to 2500 m East
            axes.update_datalim([(0, wpt.x[0]), (2500, wpt.x[0])])
            axes.autoscale_view()
            axes.set_aspect("equal", adjustable="datalim")
        else:
            axes.set(xlim=(0, 2500), ylim=(limit, 0))  # Down is positive
    legend(axes)


def _positions_3d(new: Figures, eta: Array, wpt: Waypoints) -> None:
    """Figure 7: the path and the waypoints in 3-D, with Down downwards."""
    figure = new(7, "3-D position", (9, 8))
    axes = figure.add_subplot(projection="3d")
    axes.plot(eta[:, 1], eta[:, 0], eta[:, 2], label="Actual path")
    axes.plot(wpt.y, wpt.x, wpt.z, "o", color=RED, markersize=8, label="Waypoints")
    axes.set(
        xlabel="East",
        ylabel="North",
        zlabel="Down",
        title="North-East-Down plot (m)",
    )
    axes.invert_zaxis()
    axes.view_init(elev=30, azim=-115)  # MATLAB view(-25, 30)
    legend(axes)


def plotSIMdsrv(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Plot the depth control of ``SIMdsrv``."""
    t, x = data["time"], data["x"]
    with figures(basename, display) as new:
        figure = new(1, "Stern rudder", (9, 4))
        axes = panel(
            figure,
            1,
            1,
            1,
            xlabel="Time (s)",
            title=r"Stern rudder angle $\delta_s$ (deg)",
        )
        axes.plot(t, np.rad2deg(data["delta_s"]))

        figure = new(2, "States", (11, 7))
        axes = panel(figure, 2, 2, 1, xlabel="Time (s)", title="Heave velocity (m/s)")
        axes.plot(t, x[:, 0])
        axes.invert_yaxis()  # w is positive downwards
        axes = panel(figure, 2, 2, 2, xlabel="Time (s)", title="Pitch rate q (deg/s)")
        axes.plot(t, np.rad2deg(x[:, 1]))
        axes = panel(
            figure, 2, 2, 3, xlabel="Time (s)", title=r"Pitch angle $\theta$ (deg)"
        )
        axes.plot(t, np.rad2deg(x[:, 4]), label="True")
        axes.plot(t, np.rad2deg(data["theta_d"]), label="Desired")
        legend(axes)
        axes = panel(figure, 2, 2, 4, xlabel="Time (s)", title="Depth z (m)")
        axes.plot(t, x[:, 3], label="True")
        axes.plot(t, data["z_d"], label="Desired")
        axes.invert_yaxis()
        legend(axes)
    return new.figures


def plotSIMnpsauv(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Plot the output of ``SIMnpsauv``; figures 5 to 7 are for 3-D ALOS."""
    t, x = data["time"], data["x"]
    nu, eta, u_actual = x[:, :6], x[:, 6:12], x[:, 12:17]
    u_com, current = data["u_com"], data["current"]
    alos3D = data["ControlFlag"] == 2
    with figures(basename, display) as new:
        _velocities(new, t, nu)
        _depth_and_attitude(new, t, eta, data, "Down position (m)", not alos3D, "-")

        figure = new(3, "Control signals", (9, 12))
        for i, title in enumerate(
            (
                r"Rudder $\delta_r$ (deg)",
                r"Stern-plane $\delta_s$ (deg)",
                r"Port bow plane $\delta_{bp}$ (deg)",
                r"Starboard bow plane $\delta_{bs}$ (deg)",
                "Propeller speed n (rpm)",
            )
        ):
            scale = 180 / np.pi if i < 4 else 1
            axes = panel(figure, 5, 1, i + 1, xlabel="Time (s)", title=title)
            axes.plot(t, scale * u_actual[:, i], label="Actual")
            axes.plot(t, scale * u_com[:, i], label="Commanded")
            legend(axes)

        _currents(new, t, nu, current, data["betaVc"])
        if alos3D:
            _crab_angles(new, t, nu, eta, current, data["alos"])
            _positions_2d(new, eta, data["wpt"], 250)
            _positions_3d(new, eta, data["wpt"])
    return new.figures


def plotSIMremus100(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Plot the output of ``SIMremus100``.

    Figures 5 and 7 are for 3-D ALOS, figure 6 for 2.5-D and 3-D ALOS, and
    figures 9 to 11 show the wave loads of a run with waves.
    """
    t, x = data["time"], data["x"]
    nu, ui, current = x[:, :6], data["ui"], data["current"]
    if data["KinematicsFlag"] == 1:
        eta = x[:, 6:12]
    else:  # quaternions to Euler angles
        angles = [q2euler(quat) for quat in x[:, 9:13]]
        eta = np.column_stack((x[:, 6:9], np.array(angles)))
    ControlFlag = data["ControlFlag"]
    with figures(basename, display) as new:
        _velocities(new, t, nu)
        _depth_and_attitude(
            new, t, eta, data, "Heave position (m)", ControlFlag != 4, "-."
        )

        figure = new(3, "Control signals", (9, 8))
        for i, title in enumerate(
            (
                r"Rudder command $\delta_r$ (deg)",
                r"Stern-plane command $\delta_s$ (deg)",
                "Propeller speed command n (rpm)",
            )
        ):
            axes = panel(figure, 3, 1, i + 1, xlabel="Time (s)", title=title)
            axes.plot(t, np.rad2deg(ui[:, i]) if i < 2 else ui[:, i])

        _currents(new, t, nu, current, data["betaVc"])
        if ControlFlag == 4:
            _crab_angles(new, t, nu, eta, current, data["alos"])
        if ControlFlag in (3, 4):
            _positions_2d(new, eta, data["wpt"], 150)
        if ControlFlag == 4:
            _positions_3d(new, eta, data["wpt"])

        if "tau_wave1" in data:
            for number, field, name in (
                (9, "tau_wave1", "First-order wave excitation at CO"),
                (10, "tau_wave2", "Second-order mean drift at CO"),
            ):
                figure = new(number, name, (11, 9))
                figure.suptitle(name)
                for i, label in enumerate(_DOF):
                    axes = panel(figure, 3, 2, i + 1, xlabel="Time (s)", ylabel=label)
                    axes.plot(t, data[field][:, i])
            figure = new(11, "Wave elevation", (9, 4))
            axes = panel(
                figure,
                1,
                1,
                1,
                xlabel="Time (s)",
                ylabel="Elevation (m)",
                title=(
                    f"Incident wave elevation, $H_s$ = {data['Hs']:.2f} m, "
                    f"$T_p$ = {2 * np.pi / data['w0']:.2f} s"
                ),
            )
            axes.plot(t, data["waveElevation"])
    return new.figures


def plotSIMlauvMarie(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Plot the output of ``SIMlauvMarie``; figures 5 to 7 are for 3-D ALOS."""
    t, x, tau = data["time"], data["x"], data["tau"]
    nu, eta, current = x[:, :6], x[:, 6:12], data["current"]
    environment = data["environment"]
    alos3D = data["ControlFlag"] == 2
    with figures(basename, display) as new:
        _velocities(new, t, nu)
        _depth_and_attitude(new, t, eta, data, "Down position (m)", not alos3D, "-.")

        figure = new(3, "Control forces and moments", (9, 8))
        for row, column, title in (
            (1, 0, "Surge force (N)"),
            (2, 4, "Pitch moment (N m)"),
            (3, 5, "Yaw moment (N m)"),
        ):
            axes = panel(figure, 3, 1, row, xlabel="Time (s)", title=title)
            axes.plot(t, tau[:, column])

        _currents(new, t, nu, current, data["betaVc"])
        if alos3D:
            _crab_angles(new, t, nu, eta, current, data["alos"])
            _positions_2d(new, eta, data["wpt"], 250)
            _positions_3d(new, eta, data["wpt"])

        for number, field, name in (
            (8, "tau_wave1", "Depth-attenuated generalized 1st-order wave forces"),
            (9, "tau_wave2", "Generalized 2nd-order mean wave-drift loads"),
        ):
            figure = new(number, name, (10, 12))
            figure.suptitle(f"{name} for\n{sea_state(environment)}")
            stack(figure, t, data[field].T, _DOF, legends=True)

        figure = new(10, "Wave spectrum and elevation", (10, 8))
        wave_spectrum(panel(figure, 2, 1, 1), environment)
        axes = panel(
            figure,
            2,
            1,
            2,
            xlabel="Time (s)",
            ylabel="m",
            title=f"Wave elevation for wave direction {sea_state(environment)}",
        )
        axes.plot(t, data["waveElevation"], color=BLUE)
    return new.figures


# Starting values of the command line, where they differ from the
# defaults of the functions
SETTINGS = {
    "SIMnpsauv": {"ControlFlag": 2},  # path following
}


if __name__ == "__main__":
    raise SystemExit(run_module(__name__))
