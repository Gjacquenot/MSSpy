"""Plots of the USV simulations, as in the MSS ``CRAFT/USV/SIM*.m`` scripts."""

from collections.abc import Mapping
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from ._figures import (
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
