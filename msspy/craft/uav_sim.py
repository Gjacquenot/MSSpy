"""Guidance and control of the Skywalker X8, from MSS ``SIMskywalkerX8.m``."""

from collections.abc import Mapping
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from .._simulation import time_vector
from ..gnc.guidance import LOSchi, Waypoints
from ..gnc.reference_models import LOSobserver
from ..gnc.utils import sat, satlim
from ..library.kinematics import Rquat, euler2q, q2euler, ssa
from ..library.numerical_methods import rk4
from ..library.plotting import BLACK, BLUE, GRAY, RED, Figure, figures, legend, panel
from . import run_module
from .uav import skywalkerX8


def _trimResidual(z: np.ndarray, V_a: float, P: dict) -> tuple:
    """Return ``(residual, x, ui)`` of level flight for the unknowns ``z``."""
    q_att = euler2q(z[0], z[1], 0)
    v_n = V_a * np.array([np.cos(z[2]), np.sin(z[2]), 0])
    x = np.concatenate((Rquat(q_att).T @ v_n, np.zeros(6), q_att, [1000 * z[6]]))
    ui = z[3:6]
    xdot = skywalkerX8(x, ui, None, P)[0]
    return np.append(xdot[:6], xdot[13] / 1000), x, np.array(ui)


def _trimLevelFlight(V_a: float, P: dict) -> tuple:
    """Return ``(x, ui)`` of level flight at the airspeed ``V_a``.

    MATLAB minimizes the squared residual with ``fminsearch``; here the residual
    is solved by least squares, which converges further.
    """
    solution = least_squares(
        lambda z: _trimResidual(z, V_a, P)[0],
        [-0.01, 0.16, 0.02, -0.06, -0.04, 0.44, 0.40],
        xtol=1e-15,
        ftol=1e-15,
        gtol=1e-15,
    )
    z = solution.x
    residual, x, ui = _trimResidual(z, V_a, P)
    if not (residual @ residual <= 1e-10 and 0 < z[5] < 1):
        raise ValueError(f"Could not trim level flight at {V_a:.1f} m/s")
    return x, ui


def SIMskywalkerX8(T_final: float = 90) -> dict:
    """Path following at 18 m/s and 100 m altitude in a constant wind.

    Return a dictionary with the fields of the MATLAB structure: ``time``,
    ``state``, ``input``, ``euler``, ``course``, ``courseReference``,
    ``crossTrackError``, ``airspeed``, ``alpha``, ``beta``, ``courseCommand``,
    ``airspeedReference``, ``altitudeReference``, ``windNED``, ``trim`` and
    ``waypointsNE``.

    Parameters
    ----------
    T_final
        Simulated time (s).

    MATLAB documentation
    --------------------
    From ``CRAFT/UAV/SIMskywalkerX8.m``:

    SIMskywalkerX8 simulates LOS waypoint following in a steady wind.

      SIMskywalkerX8 runs for 90 s and plots the flight histories.
      data = SIMskywalkerX8(90, false) runs without graphics.
      Use [] for the default duration. Samples occupy rows in the returned
      state, input, attitude and air-data histories. Angles are in radians.

      The example trims the nonlinear X8 model at 18 m/s, then follows four
      waypoints using LOS guidance with bank-angle, altitude and airspeed
      feedback. LOSobserver smooths the course command at each turn.

    References
      Løw-Hansen, B., Hann, R., Gryte, K., Johansen, T. A., and Deiler, C. (2025).
        Modeling and identification of a small fixed-wing UAV using
        estimated aerodynamic angles. CEAS Aeronautical Journal, 16, 501-523.
        https://doi.org/10.1007/s13272-025-00816-3

      Gryte, K., Hann, R., Alam, M., Roháč, J., Johansen, T. A., and
        Fossen, T. I. (2018). Aerodynamic modeling of the Skywalker X8
        fixed-wing unmanned aerial vehicle. 2018 International Conference on
        Unmanned Aircraft Systems (ICUAS), Dallas, TX, USA, pp. 826-835.
        https://doi.org/10.1109/ICUAS.2018.8453370

    See also skywalkerX8, LOSchi, LOSobserver, rk4.
    """
    t = time_vector(T_final, 0.01)
    if t[-1] < T_final:
        t = np.append(t, T_final)

    V_a_d, z_d = 18, -100
    v_w_n = np.array([-2.0, 4, 0])
    wpt = Waypoints(x=[0, 450, 750, 1150], y=[0, 0, 400, 400])
    Delta_h, R_switch = 85, 50

    P = skywalkerX8()
    x_trim, ui_trim = _trimLevelFlight(V_a_d, P)
    phi_trim, theta_trim, _ = q2euler(x_trim[9:13])

    x = x_trim.copy()
    x[6:9] = [0, 65, z_d]
    x[:3] = x[:3] + Rquat(x[9:13]).T @ v_w_n

    Kp_chi, Ki_chi = 1.6, 0.09
    Kp_z, Ki_z, Kd_z = 0.014, 0.0007, 0.055
    Kp_phi, Kd_phi = 0.63, 0.055
    Kp_theta, Kd_theta = 0.50, 0.10
    Kp_Va, Ki_Va = 0.07, 0.022
    K_f_chi = 0.5
    phi_max = np.deg2rad(30)
    theta_corr_max = np.deg2rad(12)
    delta_max = np.deg2rad(25)

    chi_int = z_int = Va_int = 0.0
    ui = ui_trim
    guidance = LOSchi()
    simdata = np.zeros((t.size, 27))
    for i in range(t.size):
        air = skywalkerX8(x, ui, v_w_n, P)[1]
        phi, theta, psi = q2euler(x[9:13])
        xn, yn, zn = x[6:9]
        p, q = x[3], x[4]
        v_n = air["velocityNED"]
        V_a = air["airspeed"]
        chi = np.arctan2(v_n[1], v_n[0])
        chi_ref, y_e = guidance(xn, yn, Delta_h, R_switch, wpt)
        if i == 0:
            chi_d, omega_chi_d = chi, 0.0

        e_chi = ssa(chi_d - chi)
        e_z = zn - z_d
        e_Va = V_a_d - V_a
        phi_d = sat(phi_trim + Kp_chi * e_chi + Ki_chi * chi_int, phi_max)
        theta_corr = Kp_z * e_z + Kd_z * v_n[2] + Ki_z * z_int
        theta_bank = theta_trim * (1 / np.cos(sat(phi, phi_max)) - 1)
        theta_d = theta_trim + theta_bank + sat(theta_corr, theta_corr_max)
        delta_e = ui_trim[0] + Kp_theta * (theta - theta_d) + Kd_theta * q
        delta_a = ui_trim[1] + Kp_phi * (phi_d - phi) - Kd_phi * p
        delta_elv = sat([delta_e - delta_a, delta_e + delta_a], delta_max)
        delta_t = satlim(ui_trim[2] + Kp_Va * e_Va + Ki_Va * Va_int, 0, 1)
        ui = np.array(
            [
                (delta_elv[0] + delta_elv[1]) / 2,
                (delta_elv[1] - delta_elv[0]) / 2,
                delta_t,
            ]
        )

        simdata[i] = [
            *x,
            *ui,
            phi,
            theta,
            psi,
            chi,
            chi_d,
            y_e,
            V_a,
            air["alpha"],
            air["beta"],
            chi_ref,
        ]
        if i == t.size - 1:
            break

        h_i = t[i + 1] - t[i]
        chi_d, omega_chi_d = LOSobserver(chi_d, omega_chi_d, chi_ref, h_i, K_f_chi)
        x = rk4(lambda x, *a: skywalkerX8(x, *a)[0], h_i, x, ui, v_w_n, P)
        x[9:13] = x[9:13] / np.linalg.norm(x[9:13])
        chi_int = sat(chi_int + h_i * e_chi, 1.5)
        z_int = sat(z_int + h_i * e_z, 60)
        Va_int = sat(Va_int + h_i * e_Va, 12)

    return {
        "time": t,
        "state": simdata[:, :14],
        "input": simdata[:, 14:17],
        "euler": simdata[:, 17:20],
        "course": simdata[:, 20],
        "courseReference": simdata[:, 21],
        "crossTrackError": simdata[:, 22],
        "airspeed": simdata[:, 23],
        "alpha": simdata[:, 24],
        "beta": simdata[:, 25],
        "courseCommand": simdata[:, 26],
        "airspeedReference": V_a_d,
        "altitudeReference": -z_d,
        "windNED": v_w_n,
        "trim": {"state": x_trim, "input": ui_trim},
        "waypointsNE": np.column_stack((wpt.x, wpt.y)),
    }


def plotSIMskywalkerX8(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Plot the path, errors, course, altitude, airspeed and attitude."""
    t, state = data["time"], data["state"]
    xn, yn, zn = state[:, 6], state[:, 7], state[:, 8]
    ones = np.ones_like(t)
    with figures(basename, display) as new:
        figure = new(1, "Skywalker X8 flight", (15, 8))
        axes = panel(figure, 2, 3, 1, xlabel="East (m)", ylabel="North (m)")
        wpt = data["waypointsNE"]
        axes.plot(wpt[:, 1], wpt[:, 0], "o--", color=BLACK, label="Reference path")
        axes.plot(yn, xn, color=BLUE, label="Flight path")
        axes.set_aspect("equal", adjustable="datalim")
        legend(axes)

        axes = panel(figure, 2, 3, 2, xlabel="Time (s)", ylabel="Cross-track error (m)")
        axes.plot(t, data["crossTrackError"])

        axes = panel(figure, 2, 3, 3, xlabel="Time (s)", ylabel="Angle (deg)")
        for signal, style, color, label in (
            (data["courseCommand"], "-.", GRAY, "LOS command"),
            (data["courseReference"], "--", BLACK, "Filtered course"),
            (data["course"], "-", BLUE, "Ground course"),
            (data["euler"][:, 2], ":", RED, "Heading"),
        ):
            axes.plot(t, np.rad2deg(signal), style, color=color, label=label)
        legend(axes)

        for index, reference, signal, label in (
            (4, data["altitudeReference"], -zn, "Altitude (m)"),
            (5, data["airspeedReference"], data["airspeed"], "Airspeed (m/s)"),
        ):
            axes = panel(figure, 2, 3, index, xlabel="Time (s)", ylabel=label)
            axes.plot(t, reference * ones, "--", color=BLACK, label="Reference")
            axes.plot(t, signal, color=BLUE, label="Actual")
            legend(axes)

        axes = panel(figure, 2, 3, 6, xlabel="Time (s)", ylabel="Attitude (deg)")
        axes.plot(t, np.rad2deg(data["euler"][:, 0]), label="Roll")
        axes.plot(t, np.rad2deg(data["euler"][:, 1]), label="Pitch")
        legend(axes)
    return new.figures


if __name__ == "__main__":
    raise SystemExit(run_module(__name__))
