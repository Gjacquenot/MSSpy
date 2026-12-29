"""Closed-loop USV simulations, ported from the MSS ``CRAFT/USV/SIM*.m`` scripts.

Each function returns a dictionary of time histories, with one row per sample
and angles in radians. The setup window of MATLAB becomes arguments, and the
figures of ``SIMname`` are drawn by ``plotSIMname``, in this module.

The waves are drawn from ``rng``, by default a generator seeded with 1.
"""

import warnings
from collections.abc import Mapping
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from .._simulation import RandomSource, records, time_vector
from ..gnc.control import PIDnonlinearMIMO
from ..gnc.guidance import ALOSpsi, ILOSpsi, Waypoints, addIntermediateWaypoints
from ..gnc.paths import ALOSpsiHermite, hermiteSpline
from ..gnc.reference_models import LOSobserver, refModel
from ..gnc.utils import sat, satlim
from ..hydro.maneuvering import computeManeuveringModel
from ..hydro.vessels import loadVessel
from ..library.kinematics import Hmtrx, Rzyx, ssa
from ..library.numerical_methods import invQR, rk4
from ..library.plotting import (
    BLACK,
    BLUE,
    RED,
    Figure,
    Figures,
    figures,
    legend,
    panel,
    stack,
    straight_lines_and_circles,
)
from ..library.wave_response import waveDriftRAO, waveForceRAO, waveInitialization
from . import run_module
from .usv import otter, otter_legacy, surveyUSV

Array = NDArray[np.float64]


def SIMotter(
    T_final: float = 700,
    ControlFlag: int = 1,
    useLegacy: bool = False,
    h: float = 0.05,
    Vc: float = 0.3,
    betaVc: float = np.deg2rad(30),
    wavesEnabled: bool = False,
    Hs: float = 0.2,
    w0: float = 3.0,
    beta_wave: float = np.deg2rad(140),
    *,
    rng: RandomSource | None = None,
) -> dict:
    """Simulate the Otter USV carrying a payload.

    Fields: ``time``, ``x`` (see ``otter``), ``r_d``, ``psi_d``, ``tau_wave1``,
    ``tau_wave2`` and ``waveElevation``. For the plots: ``ControlFlag``, the
    waypoints ``wpt``, ``R_switch``, the Hermite ``path`` and, with waves, the
    wave ``environment``.

    Parameters
    ----------
    T_final
        Simulated time (s).
    ControlFlag
        Control law:
        1: PID heading autopilot
        2: ALOS path following
        3: integral LOS path following
        4: ALOS path following of a Hermite spline
    useLegacy
        Use the older model otter_legacy instead of otter.
    h
        Time step (s), at most 0.1.
    Vc
        Speed of the ocean current (m/s).
    betaVc
        Direction the current flows towards, from North (rad).
    wavesEnabled
        Add the wave loads, both first-order and drift.
    Hs
        Significant wave height (m). 0: calm water.
    w0
        Peak frequency of the JONSWAP wave spectrum (rad/s).
        Best with 1.25 <= w0 * sqrt(Hs) <= 1.75.
    beta_wave
        Direction the waves travel towards, from North (rad).

    MATLAB documentation
    --------------------
    From ``CRAFT/USV/SIMotter.m``:

    SIMOTTER Unified 6-DOF maneuvering and seakeeping simulation of the Otter USV.
    The default otter.m model combines MSS-Capytaine power-based equivalent
    added mass, radiation damping and hydrostatic restoring with rigid-body
    and payload dynamics, nonlinear damping, twin-pontoon cross-flow drag,
    Coriolis and centripetal terms, propeller thrust, and ocean currents.
    First-order wave forces and second-order mean wave-drift loads are synthesized
    from the Capytaine RAOs and a directional JONSWAP spectrum. The loads are
    transformed from the dataset CG to CO and applied through the selected mass
    matrix at every RK4 stage, with RAO updates every 0.1 s. The RAOs use the
    nominal 80 kg load condition for either dynamics model. waveForceRAO
    accumulates signed encounter phase during changes in speed and heading, as
    in Fossen (2027, Ch. 10).

    Guidance and control options include heading control and path following
    along straight-line segments or cubic Hermite splines. Both dynamics
    models use midships on the centerline as CO.

    The simulation covers:
      1. PID heading autopilot without path following.
      2. Adaptive Line-of-Sight (ALOS) control for path following using
         straight lines and waypoint switching.
      3. Integral Line-of-Sight (ILOS) control for path following using
         straight lines and waypoint switching.
      4. ALOS control for path following using Hermite spline interpolation.

    Dependencies:
      otter.m                 - MSS-Capytaine Otter dynamics (default)
      otter_legacy.m          - Legacy first-principles Otter model
      refModel.m              - Reference model for autopilot systems
      ILOSpsi.m               - ILOS guidance for waypoint path following
      ALOSpsi.m               - ALOS guidance for waypoint path following
      ALOSpsiHermite          - ALOS guidance using cubic Hermite splines
      hermiteSpline.m         - Cubic Hermite spline computations
      waveInitialization.m    - Directional spectrum and force-RAO setup
      waveForceRAO.m          - First-order wave forces and elevation
      waveDriftRAO.m          - Second-order mean wave-drift loads
      LOSobserver.m           - Observer for LOS guidance

    The setup GUI and configuration validation are local functions below.

    References:
      T. I. Fossen (2027). Handbook of Marine Craft Hydrodynamics and Motion
        Control, 3rd ed., John Wiley & Sons Ltd., Chichester, UK.

      T. I. Fossen and A. P. Aguiar (2024). A Uniform Semiglobal Exponential
        Stable Adaptive Line-of-Sight (ALOS) Guidance Law for 3-D Path Following.
        Automatica, 163, 111556. https://doi.org/10.1016/j.automatica.2024.111556

      T. I. Fossen (2023). An Adaptive Line-of-sight (ALOS) Guidance Law for
        Path Following of Aircraft and Marine Craft. IEEE Transactions on Control
        Systems Technology, 31(6), 2887-2894.
        https://doi.org/10.1109/TCST.2023.3259819

    Original author: Thor I. Fossen
    Date: 2021-04-25
    Revisions:
      2023-10-14: Added heading autopilot and reference model.
      2024-04-01: Integrated ALOS/ILOS path-following control algorithms for
                  straight-line paths and Hermite splines.
      2024-07-10: Improved numerical accuracy by replacing Euler's method with RK4.
      2026-06-27: Added propeller speed saturation using limits from otter.m.
      2026-10-07: Corrected reverse-thrust control allocation (E. Krizman)
      2026-10-18: Smoothed Hermite turns using shared waypoint tangents and
                  chord-length spacing; kept intermediate waypoints only for
                  straight-line guidance and corrected Hermite search indexing.
      2026-10-26: Added an optional legacy-model checkbox to the control GUI.
                  Default to the MSS-Capytaine model; use otterDynamics for
                  both controller initialization and RK4 propagation.
                  Added current, wave and simulation settings to the setup GUI.
                  Accumulate encounter phase in waveForceRAO as in Chapter 10.
      2026-11-03: Apply the desired turn-rate limit in LOS path-following modes.
      2026-11-14: Add second-order mean wave-drift loads.
    """
    if ControlFlag not in (1, 2, 3, 4):
        raise ValueError("ControlFlag must be 1, 2, 3 or 4")
    if not 0 < h <= 0.1:
        raise ValueError("The time step must be positive and at most 0.1 s")
    if Vc < 0 or Hs < 0 or w0 <= 0:
        raise ValueError("Vc and Hs must be nonnegative and w0 positive")
    rng = np.random.default_rng(1) if rng is None else rng
    beta_c = np.mod(betaVc, 2 * np.pi)
    beta_wave = np.mod(beta_wave, 2 * np.pi)
    dynamics = otter_legacy if useLegacy else otter()

    RAO_update_period = 0.1
    nextRAOtime = 0.0
    tau_wave1, tau_wave2 = np.zeros(6), np.zeros(6)
    waveElevation = 0.0
    waveModel = None
    H_wave = np.eye(6)
    if wavesEnabled and Hs > 0:
        vessel = loadVessel("otter_80kg.mat")
        H_wave = Hmtrx(vessel["main"]["CG"])
        environment = {
            "Hs": Hs,
            "w0": w0,
            "spectrumType": "JONSWAP",
            "spreadingFlag": True,
            "numFreqIntervals": 100,
            "numDirections": 24,
        }
        environment, waveModel = waveInitialization(vessel, environment, rng=rng)

    mp = 25
    r_bP = np.array([0.19, 0, -0.35])
    wpt = Waypoints(
        x=[0, 0, 150, 150, -100, -100, 200], y=[0, 200, 200, -50, -50, 250, 250]
    )
    Delta_h, gamma_h, kappa_int, R_switch, K_f = 10, 0.001, 0.001, 5, 0.3
    psi0 = np.arctan2(wpt.y[1] - wpt.y[0], wpt.x[1] - wpt.x[0])

    path = hermiteSpline(wpt, 3, h)
    idx_start = 0

    _, _, M, B_prop, n_min, n_max = dynamics()
    k_pos, k_neg = 0.02216 / 2, 0.01289 / 2
    B_thrust_inv = invQR(B_prop / k_pos)

    T = 1
    K = T / M[5, 5]
    wn, zeta = 1.5, 1.0
    Kp = M[5, 5] * wn**2
    Kd = M[5, 5] * (2 * zeta * wn - 1 / T)
    Td, Ti = Kd / Kp, 10 / wn
    wn_d, zeta_d = 1.0, 1.0
    r_max = np.deg2rad(25.0 if ControlFlag in (2, 3) else 10.0)

    T_n = 0.1
    n = np.zeros(2)
    x = np.zeros(12)
    x[11] = psi0
    z_psi = 0.0
    psi_d, r_d, a_d = psi0, 0.0, 0.0
    if ControlFlag != 4:
        wpt = addIntermediateWaypoints(wpt, 2)

    alos, ilos, hermite = ALOSpsi(), ILOSpsi(), ALOSpsiHermite()

    def otterWithWaves(x: Array, n: Array, tau_wave: Array) -> Array:
        xdot, _, M = dynamics(x, n, mp, r_bP, Vc, beta_c)[:3]
        xdot[:6] = xdot[:6] + np.linalg.solve(M, tau_wave)
        return xdot

    data = records(
        time_vector(T_final, h),
        x=12,
        r_d=1,
        psi_d=1,
        tau_wave1=6,
        tau_wave2=6,
        waveElevation=1,
    )
    for i, t in enumerate(data["time"]):
        r, xn, yn, psi = x[5], x[6], x[7], x[11]

        if ControlFlag == 1:
            psi_ref = psi0
            if t > 100:
                psi_ref = 0.0
            if t > 500:
                psi_ref = np.deg2rad(-90)
            psi_d, r_d, a_d = refModel(
                psi_d, r_d, a_d, psi_ref, r_max, zeta_d, wn_d, h, True
            )
        else:
            if ControlFlag == 2:
                psi_ref = alos(xn, yn, Delta_h, gamma_h, h, R_switch, wpt)[0]
            elif ControlFlag == 3:
                psi_ref = ilos(xn, yn, Delta_h, kappa_int, h, R_switch, wpt)[0]
            else:
                psi_ref, idx_start, _ = hermite(
                    path.w_path,
                    path.x_path,
                    path.y_path,
                    path.dx_path,
                    path.dy_path,
                    path.pi_h,
                    xn,
                    yn,
                    h,
                    Delta_h,
                    path.pp_x,
                    path.pp_y,
                    idx_start,
                    path.N_forward,
                    gamma_h,
                )
            psi_d, r_d = LOSobserver(psi_d, r_d, psi_ref, h, K_f)
        r_d = sat(r_d, r_max)

        tau_X = 100
        tau_N = (
            (T / K) * a_d
            + (1 / K) * r_d
            - Kp * (ssa(psi - psi_d) + Td * (r - r_d) + (1 / Ti) * z_psi)
        )
        thrust_c = B_thrust_inv @ [tau_X, tau_N]
        k = np.where(thrust_c >= 0, k_pos, k_neg)
        n_c = satlim(np.sign(thrust_c) * np.sqrt(np.abs(thrust_c) / k), n_min, n_max)

        updateTime = t + 10 * np.spacing(max(1, t))
        if waveModel is not None and updateTime >= nextRAOtime:
            tau_wave1_CG, waveElevation, waveModel = waveForceRAO(
                t, waveModel, np.hypot(x[0], x[1]), x[11], beta_wave
            )
            tau_wave1 = H_wave.T @ tau_wave1_CG
            tau_wave2_CG, waveModel = waveDriftRAO(waveModel, x[11], beta_wave)
            tau_wave2 = H_wave.T @ tau_wave2_CG
            nextRAOtime = (
                np.floor(updateTime / RAO_update_period) + 1
            ) * RAO_update_period

        for name, value in (
            ("x", x),
            ("r_d", r_d),
            ("psi_d", psi_d),
            ("tau_wave1", tau_wave1),
            ("tau_wave2", tau_wave2),
            ("waveElevation", waveElevation),
        ):
            data[name][i] = value

        x = rk4(otterWithWaves, h, x, n, tau_wave1 + tau_wave2)
        n = satlim(n + h / T_n * (n_c - n), n_min, n_max)
        z_psi = z_psi + h * ssa(psi - psi_d)
    data.update(ControlFlag=ControlFlag, wpt=wpt, R_switch=R_switch, path=path)
    if waveModel is not None:
        data["environment"] = environment | {"beta_wave": beta_wave}
    return data


def SIMsurveyUSV(T_final: float = 120, *, rng: RandomSource | None = None) -> dict:
    """Station keeping of the survey USV in beam seas, without and with a gyro.

    Return ``time`` and the two runs ``off`` and ``on`` (roll gyrostabilizer),
    each with the fields ``time``, ``nu``, ``eta``, ``gimbal = [alpha, rate]``,
    ``tau_cmd``, ``tau_p``, ``tau_dp``, ``tau_wave1`` and ``waveElevation``. A
    run stops with a warning if the gimbal reaches its travel limit.

    Parameters
    ----------
    T_final
        Simulated time (s).

    MATLAB documentation
    --------------------
    From ``CRAFT/USV/SIMsurveyUSV.m``:

    SIMsurveyUSV  Stationkeeping and gyroscopic roll damping in beam seas.
    Run SIMsurveyUSV to plot the gyro-off and gyro-on responses. The reported
    reduction compares the roll RMS values over the common time interval.
    The same long-crested realization supplies all six first-order loads
    from waveForceRAO at 90 degrees relative to the fixed reference heading.
    Following Fossen (2027), eta, nu, M and the logged loads refer to CO.
    The suffix _CG identifies quantities referred to CG. The hull and gyro
    equations are integrated at CG using the Capytaine data.

    Original author: Thor I. Fossen
    Date:      2026-12-04
    """
    rng = np.random.default_rng(1) if rng is None else rng
    vessel = loadVessel("surveyUSV.mat")
    r_bG = np.ravel(vessel["main"]["CG"])

    h = 0.01
    t = time_vector(T_final, h)
    eta_ref = np.zeros(3)
    beta_wave = eta_ref[2] + np.pi / 2
    wn_dp = np.diag([0.3, 0.3, 0.6])
    zeta_dp = np.eye(3)
    T_f = 8

    environment = {
        "Hs": 0.25,
        "w0": 3.4,
        "spectrumType": "JONSWAP",
        "spreadingFlag": False,
        "numFreqIntervals": 128,
        "numDirections": 1,
    }
    calibration = vessel["powerBased"]
    vessel = computeManeuveringModel(
        vessel,
        environment["w0"],
        calibration["T_126"],
        calibration["delta_zeta_345"],
    )
    H, Hinv = Hmtrx(r_bG), Hmtrx(-r_bG)
    M = H.T @ vessel["M"] @ H

    rotor_mass, rotor_radii = 60, np.array([0.12, 0.24])
    spin_speed = 8000 * 2 * np.pi / 60
    gyro = {
        "K_g": 0.5 * rotor_mass * np.sum(rotor_radii**2) * spin_speed,
        "I_g": 5,
        "G_g": 80,
        "B_g": 16,
        "D_g": 4,
        "K_coulomb": 0,
        "delta": 0,
        "alpha_max": np.deg2rad(60),
        "tau_max": 300,
    }
    b = vessel["D"][3, 3]
    zeta_roll = 0.25
    gyro["k"] = 2 * zeta_roll * np.sqrt(vessel["M"][3, 3] * vessel["G"][3, 3]) - b
    if not gyro["k"] > 0:
        raise ValueError("Choose a target roll damping ratio above the hull value")
    gyro["lambda"] = 0.6
    gain_bound = gyro["K_g"] ** 2 * (b + gyro["k"]) / (4 * b * gyro["k"])
    gyro["K_v"] = 1.5 * gain_bound

    # Wave loads of an independent 20 Hz sampling, the same for both runs
    _, waveModel = waveInitialization(vessel, environment, "force", rng=rng)
    wave_t = np.linspace(0, t[-1], int(np.ceil(t[-1] / 0.05)) + 1)
    wave_samples = np.zeros((wave_t.size, 7))
    for i, ti in enumerate(wave_t):
        tau_wave1_CG, elevation, waveModel = waveForceRAO(
            ti, waveModel, 0, eta_ref[2], beta_wave
        )
        wave_samples[i] = [elevation, *tau_wave1_CG]
    waves = np.column_stack([np.interp(t, wave_t, column) for column in wave_samples.T])
    tau_wave1_CG = waves[:, 1:]
    tau_wave1 = tau_wave1_CG @ H
    waveElevation = waves[:, 0]

    r_nG_initial = Rzyx(0, 0, eta_ref[2]) @ r_bG
    result = {"time": t}
    for run in ("off", "on"):
        gyro["enabled"] = run == "on"
        controller = PIDnonlinearMIMO()
        x_CG = np.zeros(14)
        x_CG[[6, 7, 11]] = eta_ref
        data = records(
            t,
            nu=6,
            eta=6,
            gimbal=2,
            tau_cmd=1,
            tau_p=1,
            tau_dp=6,
            tau_wave1=6,
            waveElevation=1,
        )
        last = t.size
        for i in range(t.size):
            if abs(x_CG[12]) >= gyro["alpha_max"]:
                warnings.warn(
                    f"Gimbal travel limit reached near t = {t[i]:.2f} s",
                    stacklevel=2,
                )
                last = i
                break
            nu = Hinv @ x_CG[:6]
            eta = x_CG[6:12].copy()
            R = Rzyx(*eta[3:])
            eta[:3] = eta[:3] + (r_nG_initial - R @ r_bG)

            tau_dp = controller(eta, nu, eta_ref, M, wn_dp, zeta_dp, T_f, h)
            tau_ext_CG = Hinv.T @ tau_dp + tau_wave1_CG[i]
            _, tau_cmd, tau_p = surveyUSV(x_CG, tau_ext_CG, vessel, gyro)
            for name, value in (
                ("nu", nu),
                ("eta", eta),
                ("gimbal", x_CG[12:14]),
                ("tau_cmd", tau_cmd),
                ("tau_p", tau_p),
                ("tau_dp", tau_dp),
                ("tau_wave1", tau_wave1[i]),
                ("waveElevation", waveElevation[i]),
            ):
                data[name][i] = value
            x_CG = rk4(
                lambda x, *a: surveyUSV(x, *a)[0],
                h,
                x_CG,
                tau_ext_CG,
                vessel,
                gyro,
            )
        result[run] = {name: values[:last] for name, values in data.items()}
    return result


Array = NDArray[np.float64]

_DOF = ("Surge (N)", "Sway (N)", "Heave (N)")
_DOF += ("Roll (N m)", "Pitch (N m)", "Yaw (N m)")
_VELOCITIES = ("Surge velocity (m/s)", "Sway velocity (m/s)", "Heave velocity (m/s)")
_VELOCITIES += ("Roll rate (deg/s)", "Pitch rate (deg/s)", "Yaw rate (deg/s)")


def plotSIMotter(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Plot the output of ``SIMotter``; figures 5 to 7 are for runs with waves."""
    t, x = data["time"], data["x"]
    nu, eta, wpt = x[:, :6], x[:, 6:12], data["wpt"]
    ControlFlag = data["ControlFlag"]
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
        axes.plot(eta[:, 1], eta[:, 0], color=BLUE, label="Vehicle position")
        if ControlFlag in (2, 3):
            straight_lines_and_circles(axes, wpt.x, wpt.y, data["R_switch"])
        elif ControlFlag == 4:
            path = data["path"]
            axes.plot(path.y_path, path.x_path, color=RED, label="Hermite spline")
            axes.plot(wpt.y, wpt.x, "o", color=BLACK, label="Waypoints")
        axes.set_aspect("equal", adjustable="datalim")
        legend(axes)

        figure = new(2, "Velocities", (9, 12))
        rows = stack(
            figure,
            t,
            [*nu[:, :3].T, *np.rad2deg(nu[:, 3:6]).T],
            _VELOCITIES,
        )
        rows[2].invert_yaxis()  # w is positive downwards
        rows[-1].lines[0].set_label("r")
        rows[-1].plot(t, np.rad2deg(data["r_d"]), label="$r_d$")
        legend(rows[-1])

        figure = new(3, "Speed, heave and Euler angles", (9, 12))
        for row, signal, title in (
            (1, np.hypot(nu[:, 0], nu[:, 1]), "Speed (m/s)"),
            (2, eta[:, 2], "Heave position (m)"),
            (3, np.rad2deg(eta[:, 3]), "Roll angle (deg)"),
            (4, np.rad2deg(eta[:, 4]), "Pitch angle (deg)"),
        ):
            axes = panel(figure, 5, 1, row, title=title)
            axes.plot(t, signal)
            if row == 2:  # heave is positive downwards
                axes.invert_yaxis()
        axes = panel(figure, 5, 1, 5, xlabel="Time (s)", title="Yaw angle (deg)")
        axes.plot(t, np.rad2deg(np.unwrap(eta[:, 5])), label=r"$\psi$")
        axes.plot(t, np.rad2deg(np.unwrap(data["psi_d"])), label=r"$\psi_d$")
        legend(axes)

        if "environment" in data:
            _waves(new, data, t)
    return new.figures


def _waves(new: Figures, data: Mapping, t: Array) -> None:
    """Figures 5 to 7: wave loads, wave spectrum and wave elevation."""
    environment = data["environment"]
    for number, field, name in (
        (5, "tau_wave1", "Generalized first-order wave forces at CO"),
        (6, "tau_wave2", "Generalized second-order mean wave-drift loads at CO"),
    ):
        figure = new(number, name, (10, 12))
        figure.suptitle(name)
        stack(figure, t, data[field].T, _DOF, as_title=False)

    figure = new(7, "Wave spectrum and elevation", (10, 8))
    axes = panel(
        figure,
        2,
        1,
        1,
        xlabel="Omega (rad/s)",
        title=f"{environment['spectrumType']} spectrum",
    )
    Omega = np.asarray(environment["Omega"])
    S_M = np.asarray(environment["S_M"]).reshape(Omega.size, -1)
    mu = np.atleast_1d(environment["mu"])
    if environment["spreadingFlag"]:
        for angle in (0, np.pi / 4, np.pi / 2):
            i = int(np.argmin(np.abs(mu - angle)))
            axes.plot(Omega, S_M[:, i], label=rf"$\mu$ = {np.rad2deg(mu[i]):.1f} deg")
        axes.set_ylabel(r"m$^2$ s/rad")
    else:
        axes.plot(Omega, S_M[:, 0], label=r"$S(\omega)$")
        axes.set_ylabel(r"m$^2$ s")
    w0 = environment["w0"]
    axes.plot(
        [w0, w0],
        [0, S_M.max()],
        "-.",
        color=RED,
        label=rf"$\omega_0$ = {w0:.2f} rad/s",
    )
    legend(axes)
    axes = panel(
        figure,
        2,
        1,
        2,
        xlabel="Time (s)",
        ylabel="m",
        title=(
            f"Wave elevation: $H_s$ = {environment['Hs']:.2f} m, "
            rf"$\beta_{{wave}}$ = {np.rad2deg(environment['beta_wave']):.1f} deg"
        ),
    )
    axes.plot(t, data["waveElevation"], color=BLUE)


def plotSIMsurveyUSV(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Compare the roll of ``SIMsurveyUSV`` without and with the gyrostabilizer."""
    off, on = data["off"], data["on"]
    t = data["time"]
    n = min(len(off["eta"]), len(on["eta"]))
    t_on = t[: len(on["eta"])]
    with figures(basename, display) as new:
        figure = new(1, "surveyUSV beam-sea stationkeeping", (9, 9))
        axes = panel(figure, 3, 1, 1, ylabel="Roll (deg)")
        axes.plot(t[:n], np.rad2deg(off["eta"][:n, 3]), label="Gyro off")
        axes.plot(t[:n], np.rad2deg(on["eta"][:n, 3]), label="Gyro on")
        legend(axes)
        axes = panel(figure, 3, 1, 2, ylabel="Gimbal angle (deg)")
        axes.plot(t_on, np.rad2deg(on["gimbal"][:, 0]))
        axes = panel(
            figure,
            3,
            1,
            3,
            xlabel="Time (s)",
            ylabel="Precession torque (N m)",
        )
        axes.plot(t_on, on["tau_cmd"], "--", label="Commanded")
        axes.plot(t_on, on["tau_p"], label="Applied")
        legend(axes)
    return new.figures


# Starting values of the command line, where they differ from the
# defaults of the functions
SETTINGS = {
    "SIMotter": {"ControlFlag": 2, "wavesEnabled": True},
}


if __name__ == "__main__":
    raise SystemExit(run_module(__name__))
