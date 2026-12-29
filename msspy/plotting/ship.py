"""Plots of the ship and rig simulations, as in the MSS ``SIM*.m`` scripts."""

from collections.abc import Mapping
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from ..library.kinematics import ssa
from ._figures import (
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


def plotSIMclarke83(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Plot the output of ``SIMclarke83``: path, speed and yaw angle.

    With ``basename``, figure ``n`` is saved at 300 dpi as
    ``<basename>_fig<n>.png``. ``display`` shows the figures. Return the
    figures by their MATLAB figure number. The other plot functions of this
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
