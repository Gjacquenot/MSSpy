"""Figures of the vehicle control examples, as in ``mssExamples``."""

from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from .._figures import BLACK, BLUE, RED, Figure, figures, legend, panel

Array = NDArray[np.float64]

_TIME = "Time (s)"


def plotExMovingMass(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Plot the pitch angle and the moving mass of ``exMovingMass``."""
    t, xmax = data["t"], data["xmax"]
    with figures(basename, display) as new:
        figure = new(1, "Moving-mass pitch control", (9, 9))
        axes = panel(
            figure,
            3,
            1,
            1,
            xlabel=_TIME,
            ylabel=r"$\theta$ (deg)",
            title="Desired and actual pitch angles",
        )
        axes.plot(t, np.rad2deg(data["theta"]), "-.", color=BLACK, label=r"$\theta$")
        axes.plot(t, np.rad2deg(data["theta_d"]), color=BLACK, label=r"$\theta_d$")
        axes.set(xlim=(0, t[-1]), ylim=(-40, 20))
        legend(axes)
        axes = panel(
            figure,
            3,
            1,
            2,
            xlabel=_TIME,
            ylabel="$x_p$ (m)",
            title="Moving-mass position",
        )
        axes.plot(t, data["xP"], "-.", color=BLACK, label="$x_p$")
        axes.plot(t, data["xPd"], color=BLACK, label="$x_{p,d}$")
        for sign, label in ((1, "$\\pm x_{max}$"), (-1, None)):
            limit = np.full(t.size, sign * xmax)
            axes.plot(t, limit, "--", color=BLACK, linewidth=1, label=label)
        axes.set(xlim=(0, t[-1]), ylim=(-0.4, 0.4))
        legend(axes)
        axes = panel(
            figure,
            3,
            1,
            3,
            xlabel=_TIME,
            ylabel="Force (N)",
            title="Moving-mass actuator force",
        )
        axes.plot(t, data["tau_p"], color=BLACK, label=r"$\tau_p$")
        axes.plot(t, data["tau_ca"], "-.", color=BLACK, label=r"$\tau_{ca}$")
        axes.set_xlim(0, t[-1])
        legend(axes)
    return new.figures


def plotExUSVgyrostab(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Plot roll, yaw and gimbal angle of ``exUSVgyrostab``, gyro off and on."""
    off, on = data["gyroOff"], data["gyroOn"]
    limit = np.rad2deg(data["gyro"]["alphaMax"])
    end = off["t"][-1]
    reduction = data["rollReductionPercent"]
    title = (
        f"Roll RMS reduction {reduction:.1f}% ({data['rmsStart']:g} to {end:g} s)"
        if np.isfinite(reduction)
        else "Roll RMS reduction unavailable"
    )
    with figures(basename, display) as new:
        figure = new(1, "Survey USV gyrostabilization", (10, 9))
        for row, (column, ylabel) in enumerate(((9, "Roll (deg)"), (11, "Yaw (deg)"))):
            axes = panel(figure, 3, 1, row + 1, ylabel=ylabel)
            for run, color, label in ((off, RED, "Gyro off"), (on, BLUE, "Gyro on")):
                angle = np.rad2deg(run["x"][:, column])
                axes.plot(run["t"], angle, color=color, label=label)
            axes.set_xlim(0, end)
            if row == 0:
                axes.set_title(title)
                legend(axes)
        axes = panel(figure, 3, 1, 3, xlabel=_TIME, ylabel="Gimbal (deg)")
        axes.plot(on["t"], np.rad2deg(on["x"][:, 12]), color=BLUE)
        axes.plot([0, end], [limit, limit], ":", color=BLACK)
        axes.plot([0, end], [-limit, -limit], ":", color=BLACK)
        axes.set_xlim(0, end)
    return new.figures


def _outlines(eta: Array, indices: Sequence[int]) -> None:
    """The ship shape of the script at the given samples, as (east, north)."""
    length, beam = 7, 1.5
    across = np.array([0, beam / 2, beam / 2, -beam / 2, -beam / 2, 0])
    along = np.array(
        [length / 2, length / 3.5, -length / 2, -length / 2, length / 3.5, length / 2]
    )
    angle, radius = np.arctan2(across, along), np.hypot(along, across)
    for i in indices:
        north, east, psi = eta[i]
        yield east + radius * np.sin(angle + psi), north + radius * np.cos(angle + psi)


def _equally_spaced(x: Array, y: Array, number: int) -> list[int]:
    """Indices of ``number`` samples at equal distances along a path."""
    length = np.concatenate(([0], np.cumsum(np.hypot(np.diff(x), np.diff(y)))))
    distances = np.linspace(0, length[-1], number)
    indices = [int(np.argmin(np.abs(length - d))) for d in distances]
    return list(dict.fromkeys(indices))  # unique, in the order found


def plotExWOPC(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Plot the weather-optimal positioning of ``exWOPC``.

    Figure 1 has the heading and the centre of the virtual circle, and figure 2
    the path with the ship, the load direction w and the circle.
    """
    t = data["time"] / 60  # minutes
    eta, p0 = data["eta"], data["p0"]
    north, east = eta[:, 0], eta[:, 1]
    with figures(basename, display) as new:
        figure = new(1, "Heading and circle centre", (9, 7))
        axes = panel(
            figure,
            2,
            1,
            1,
            xlabel="Time (min)",
            title="Weather-optimal heading (deg)",
        )
        axes.plot(
            t, np.rad2deg(eta[:, 2]), "-.", color=RED, label=r"Heading angle, $\psi$"
        )
        optimal = np.rad2deg(data["headingEquilibrium"])
        axes.plot(t[[0, -1]], [optimal, optimal], color=BLACK, label="Optimal heading")
        axes.legend(loc="best")
        axes = panel(
            figure,
            2,
            1,
            2,
            xlabel="Time (min)",
            title="Virtual-circle center coordinates (m)",
        )
        axes.plot(t, p0[:, 0], "-.", color=RED, label="$x_0$ (m)")
        axes.plot(t, p0[:, 1], color=BLUE, label="$y_0$ (m)")
        axes.legend(loc="best")

        figure = new(2, "Weather-optimal positioning", (11, 8))
        axes = panel(
            figure,
            1,
            1,
            1,
            xlabel="East (m)",
            ylabel="North (m)",
            title="Weather-optimal positioning response",
        )
        load = np.array([data["loadNED"][1], data["loadNED"][0]])
        start = np.array([70.0, 0.0])
        head = start + 15 * load / np.linalg.norm(load)
        back = 0.5 * (start - head) / 2.5
        c, s = np.cos(np.pi / 8), np.sin(np.pi / 8)
        barbs = [head + back @ np.array([[c, -s * k], [s * k, c]]) for k in (1, -1)]
        axes.fill(*np.array([head, *barbs]).T, color=BLACK)
        axes.plot(*np.column_stack((start, head)), color=BLACK, linewidth=2)
        axes.text(*((start + head) / 2 + [0, 5]), "w", fontsize=12)
        axes.plot(east[::3], north[::3], color=BLACK)

        theta = np.linspace(0, 628, 629) / 100  # MATLAB's 0:0.01:2*pi
        R_d, p_d = data["R_d"], data["p_d"]
        (circle,) = axes.plot(
            p_d[1] + R_d * np.sin(theta), p_d[0] + R_d * np.cos(theta), color=RED
        )
        ends = list(dict.fromkeys((0, t.size - 1)))
        between = [i for i in _equally_spaced(north, east, 20) if i not in ends]
        for outline in _outlines(eta, between):
            axes.plot(*outline, color=BLUE)
        for outline in _outlines(eta, ends):
            axes.fill(*outline, color=BLACK)

        centres = _equally_spaced(p0[:, 0], p0[:, 1], 6)
        centres = list(dict.fromkeys((*centres[:-1], t.size - 1)))
        for i in centres[1:]:
            axes.plot(
                p0[i, 1] + R_d * np.sin(theta),
                p0[i, 0] + R_d * np.cos(theta),
                color=RED,
                linewidth=1,
            )
        (track,) = axes.plot(p0[:, 1], p0[:, 0], "--", color=BLACK)
        axes.set_aspect("equal")
        axes.set(xlim=(-80, 140), ylim=(-80, 80))
        legend(
            axes,
            [circle, track],
            ["Virtual-circle snapshots", "Circle-center trajectory"],
        )
    return new.figures
