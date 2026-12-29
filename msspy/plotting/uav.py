"""Plots of the Skywalker X8 simulation, as in MSS ``SIMskywalkerX8.m``."""

from collections.abc import Mapping
from pathlib import Path

import numpy as np

from ._figures import BLACK, BLUE, GRAY, RED, Figure, figures, legend, panel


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
