"""Plots of the BlueROV2 simulations, as in the MSS ``CRAFT/ROV/SIM*.m``."""

from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from ._figures import RED, Figure, figures, legend, panel

Array = NDArray[np.float64]

_VELOCITIES = ("Surge u (m/s)", "Sway v (m/s)", "Heave w (m/s)")
_VELOCITIES += ("Roll rate p (deg/s)", "Pitch rate q (deg/s)", "Yaw rate r (deg/s)")
_LOADS = ("Surge force (N)", "Sway force (N)", "Heave force (N)")
_LOADS += ("Roll moment (N m)", "Pitch moment (N m)", "Yaw moment (N m)")


def _components(
    figure: Figure, t: Array, signals: Array, labels: Sequence[str]
) -> None:
    """Translational components on the left and rotational ones on the right."""
    for dof, index in enumerate((1, 3, 5, 2, 4, 6)):
        axes = panel(figure, 3, 2, index, ylabel=labels[dof])
        axes.plot(t, signals[:, dof])
        if index >= 5:
            axes.set_xlabel("Time (s)")


def _plot(
    data: Mapping, basename: str | Path | None, display: bool, vehicle: str
) -> dict[int, Figure]:
    t, x, rpm = data["time"], data["x"], data["rpm"]
    nu, eta, wpt = x[:, :6], x[:, 6:12], data["wpt"]
    with figures(basename, display) as new:
        figure = new(1, f"{vehicle} Depth and Path Following", (11, 5))
        axes = panel(figure, 1, 2, 1, xlabel="Time (s)", ylabel="Depth (m)")
        axes.plot(t, eta[:, 2], label="Actual depth")
        axes.plot(t, data["z_d"], "--", label="Depth setpoint")
        axes.invert_yaxis()
        legend(axes)
        axes = panel(figure, 1, 2, 2, xlabel="East (m)", ylabel="North (m)")
        axes.plot(eta[:, 1], eta[:, 0], label="Actual path")
        axes.plot(wpt.y, wpt.x, "o--", color=RED, label="Waypoint path")
        axes.set_aspect("equal", adjustable="datalim")
        legend(axes)

        signals = np.column_stack((nu[:, :3], np.rad2deg(nu[:, 3:])))
        figure = new(3, f"{vehicle} Body Velocities", (11, 9))
        _components(figure, t, signals, _VELOCITIES)
        figure.axes[2].invert_yaxis()  # w is positive downwards

        figure = new(4, f"{vehicle} Euler Angles and Heading Tracking", (9, 8))
        angles = np.rad2deg(eta[:, 3:6])
        for row, label in enumerate(("Roll (deg)", "Pitch (deg)", "Heading (deg)")):
            axes = panel(figure, 3, 1, row + 1, ylabel=label)
            axes.plot(t, angles[:, row], label="Actual heading" if row == 2 else None)
        axes.plot(t, np.rad2deg(data["psi_d"]), "--", label="Desired ALOS heading")
        axes.set_xlabel("Time (s)")
        legend(axes)

        _components(
            new(5, f"{vehicle} Total Wave Loads", (11, 9)),
            t,
            data["tau_wave1"] + data["tau_wave2"],
            _LOADS,
        )

        n = rpm.shape[1]
        rows = (n + 1) // 2
        figure = new(6, f"{vehicle} Thruster Speeds", (11, 2.5 * rows + 1))
        for j in range(n):
            axes = panel(figure, rows, 2, j + 1, ylabel=f"Thruster {j + 1} (rpm)")
            axes.plot(t, rpm[:, j], label="Applied")
            axes.plot(t, data["rpm_cmd"][:, j], "--", label="Commanded")
            if j == 0:
                legend(axes)
            if j >= n - 2:
                axes.set_xlabel("Time (s)")
    return new.figures


def plotSIMblueROV2(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Plot the output of ``SIMblueROV2``."""
    return _plot(data, basename, display, "BlueROV2")


def plotSIMblueROV2Heavy(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Plot the output of ``SIMblueROV2Heavy``."""
    return _plot(data, basename, display, "BlueROV2 Heavy")
