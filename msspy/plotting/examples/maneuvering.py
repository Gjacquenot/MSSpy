"""Figures of the maneuvering examples, as in ``mssExamples``."""

from collections.abc import Mapping
from pathlib import Path

import numpy as np

from .._figures import BLUE, RED, Figure, figures, legend, panel

_TIME = "Time (s)"


def plotExPullout(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Yaw rates of the pullout tests: Mariner (figure 1) and tanker (figure 2)."""
    with figures(basename, display) as new:
        for number, ship in enumerate(("mariner", "tanker"), 1):
            t, r1, r2 = data[ship]
            figure = new(number, f"Pullout test, {ship}", (9, 5))
            axes = panel(
                figure, 1, 1, 1, xlabel=_TIME, title=f"Yaw rate r (deg/s), {ship}"
            )
            axes.plot(t, r1, color=BLUE, label="Rudder to one side")
            axes.plot(t, r2, "--", color=BLUE, label="Rudder to the other side")
            axes.plot(t, np.zeros(t.size), color=RED, linewidth=1)
            legend(axes)
    return new.figures


def plotExTurnCircle(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Plot the turning circles of the Mariner and the container ship.

    Figures 1 and 2 are the path and the yaw rate and speed of the Mariner, 3
    and 4 those of the container ship.
    """
    with figures(basename, display) as new:
        for first, ship in ((1, "mariner"), (3, "container")):
            run = data[ship]
            # MATLAB's sample round(t_rudderexecute / h), counted from 1
            execute = int(np.sum(run.t < data["t_rudderexecute"] - 0.05)) - 1
            turned = np.nonzero(np.floor(np.abs(run.psi) + 0.5) >= 90)[0][0]
            figure = new(first, f"Turning circle, {ship}", (8, 8))
            axes = panel(
                figure,
                1,
                1,
                1,
                xlabel="x-position",
                ylabel="y-position",
                title=f"Turning circle, {ship}",
            )
            start = run.x[execute], run.y[execute]
            axes.plot(run.x, run.y, color=BLUE, label="Path")
            axes.plot(*start, color=BLUE)
            axes.plot(*start, "*", color=RED, markersize=10, label="Rudder execute")
            axes.plot(
                run.x[turned], run.y[turned], "o", color=RED, label="90 deg heading"
            )
            axes.set_aspect("equal", adjustable="datalim")
            legend(axes)
            figure = new(first + 1, f"Yaw rate and speed, {ship}", (9, 7))
            for row, (values, title) in enumerate(
                ((run.r, "Yaw rate r (deg/s)"), (run.U, "Speed U (m/s)"))
            ):
                axes = panel(figure, 2, 1, row + 1, xlabel=_TIME, title=title)
                axes.plot(run.t, values)
    return new.figures


def plotExZigZag(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Plot the zigzag tests of the Mariner, container ship and Remus 100.

    Figures 1, 3 and 5 are the paths, and 2, 4 and 6 the heading, rudder angle
    and speed.
    """
    auv = data["remus100"]
    runs = []
    for ship in ("mariner", "container"):
        run = data[ship]
        delta = data["delta_c"][ship]
        runs.append((ship, run.t, run.x, run.y, run.psi, delta, run.U))
    north, east, psi = auv.states[:, 6], auv.states[:, 7], auv.states[:, 11]
    runs.append(("Remus 100", auv.t, north, east, np.rad2deg(psi), auv.delta_c, auv.U))
    with figures(basename, display) as new:
        for index, (name, t, north, east, psi, delta_c, U) in enumerate(runs):
            figure = new(2 * index + 1, f"Zigzag test, {name}", (8, 8))
            axes = panel(
                figure,
                1,
                1,
                1,
                xlabel="East",
                ylabel="North",
                title=f"Zigzag test, {name}",
            )
            axes.plot(east, north)
            axes.set_aspect("equal", adjustable="datalim")
            figure = new(2 * index + 2, f"Heading and speed, {name}", (9, 7))
            axes = panel(figure, 2, 1, 1, xlabel=_TIME, title=r"Yaw angle $\psi$ (deg)")
            axes.plot(t, psi, color=BLUE, label=r"$\psi$")
            axes.plot(t, np.rad2deg(delta_c), color=RED, label=r"$\delta_c$")
            legend(axes)
            axes = panel(figure, 2, 1, 2, xlabel=_TIME, title="Speed U (m/s)")
            axes.plot(t, U)
    return new.figures


def plotExRRD1(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Bode plot of the yaw and roll models of ``exRRD1``, full and decoupled."""
    w = data["w"]
    models = (
        ("yaw", ":", 1.5, "Yaw model", 0),
        ("red_yaw", "-", 1.5, "Decoupled yaw model", 0),
        ("roll", "-", 2.5, "Roll model", -180),
        ("red_roll", "-", 1.5, "Decoupled roll model", 0),
    )
    with figures(basename, display) as new:
        figure = new(1, "Yaw and roll models", (9, 8))
        gain = panel(figure, 2, 1, 1, xlabel="Frequency (rad/s)", title="Gain (dB)")
        phase = panel(figure, 2, 1, 2, xlabel="Frequency (rad/s)", title="Phase (deg)")
        for key, style, width, label, shift in models:
            model = data[key]
            gain.semilogx(
                w, 20 * np.log10(model["mag"]), style, linewidth=width, label=label
            )
            angle = np.rad2deg(model["phase"]) + shift
            phase.semilogx(w, angle, style, linewidth=width)
        gain.axis((0.001, 1, -40, 10))
        gain.legend(loc="lower left")
    return new.figures


def plotExRRD2(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Plot yaw, roll and rudder angle of the rudder-roll damping in ``exRRD2``."""
    t, x = data["t"], data["x"]
    with figures(basename, display) as new:
        figure = new(1, "Rudder-roll damping", (9, 8))
        axes = panel(figure, 3, 1, 1, xlabel=_TIME, title=r"Yaw angle $\psi$ (deg)")
        axes.plot(t, np.rad2deg(x[:, 5]), label=r"$\psi$")
        desired = np.full(t.size, np.rad2deg(data["psi_d"]))
        axes.plot(t, desired, linewidth=2, label=r"$\psi_d$")
        legend(axes)
        for row, (column, title) in enumerate(
            ((7, r"Roll angle $\phi$ (deg)"), (8, r"Rudder angle $\delta$ (deg)")), 2
        ):
            axes = panel(figure, 3, 1, row, xlabel=_TIME, title=title)
            axes.plot(t, np.rad2deg(x[:, column]))
    return new.figures


def plotExRRD3(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Plot the step response of the container ship in ``exRRD3``."""
    t, x = data["t"], data["x"]
    with figures(basename, display) as new:
        figure = new(1, "Rudder step response", (9, 8))
        axes = panel(
            figure,
            3,
            1,
            1,
            xlabel=_TIME,
            title="Roll and yaw angle for a 50 s step in rudder angle (deg)",
        )
        axes.plot(t, np.rad2deg(x[:, 5]), label=r"$\psi$ (yaw angle)")
        axes.plot(t, 10 * np.rad2deg(x[:, 7]), label=r"$10 \cdot \phi$ (roll angle)")
        legend(axes)
        axes = panel(figure, 3, 1, 2, xlabel=_TIME, title="Rudder angle (deg)")
        axes.plot(t, np.rad2deg(x[:, 8]))
        axes = panel(figure, 3, 1, 3, xlabel=_TIME, title="Ship speed (m/s)")
        axes.plot(t, data["U"])
    return new.figures


def plotExManeuveringModel(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Compare the Cummins and maneuvering models, one figure per vessel.

    Velocities are on the left and positions on the right.
    """
    velocities = ((0, "Surge velocity (m/s)"), (1, "Sway velocity (m/s)"))
    velocities += ((5, "Yaw velocity (deg/s)"),)
    positions = ((2, "Vertical (heave) position (m)"), (3, "Roll angle (deg)"))
    positions += ((4, "Pitch angle (deg)"),)
    with figures(basename, display) as new:
        for number, run in enumerate(data.values(), 1):
            t = run["t"]
            figure = new(number, run["vesselType"], (11, 9))
            figure.suptitle(run["vesselType"])
            for column, (names, rows) in enumerate(
                (
                    (("eta_dot", "eta_dot_eq"), velocities),
                    (("eta_cummins", "eta_eq"), positions),
                )
            ):
                for row, (dof, title) in enumerate(rows):
                    axes = panel(figure, 3, 2, 2 * row + column + 1, title=title)
                    for name, style, color, label in (
                        (names[0], "-.", BLUE, "Cummins equation"),
                        (names[1], "-", RED, "Maneuvering model"),
                    ):
                        values = run[name][:, dof]
                        if dof >= 3:
                            values = np.rad2deg(values)
                        axes.plot(t, values, style, color=color, label=label)
                    if dof == 2:
                        axes.invert_yaxis()  # heave is positive downwards
                    if row == 2:
                        axes.set_xlabel(_TIME)
                    legend(axes)
    return new.figures
