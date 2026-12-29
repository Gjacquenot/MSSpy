"""Plots of ``SIMhydroVessel``, as in MSS ``plotSIMhydroVessel.m``."""

from collections.abc import Mapping
from pathlib import Path

import numpy as np

from ..library.kinematics import ssa
from ._figures import (
    BLUE,
    Figure,
    figures,
    legend,
    panel,
    sea_state,
    stack,
    wave_spectrum,
)

_DOF = ("Surge (N)", "Sway (N)", "Heave (N)")
_DOF += ("Roll (Nm)", "Pitch (Nm)", "Yaw (Nm)")


def plotSIMhydroVessel(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Plot motion, control forces, wave loads and waves of ``SIMhydroVessel``."""
    t, eta, nu = data["time"], data["eta"], data["nu"]
    environment = data["environment"]
    angles = np.rad2deg(ssa(eta[:, 3:6]))
    with figures(basename, display) as new:
        figure = new(1, "Position and attitude", (11, 10))
        axes = panel(
            figure,
            3,
            2,
            1,
            xlabel="East (m)",
            ylabel="North (m)",
            title="North-East positions (m)",
        )
        axes.plot(eta[:, 1], eta[:, 0])
        axes = panel(figure, 3, 2, 2, xlabel="Time (s)", title="Down position (m)")
        axes.plot(t, eta[:, 2])
        axes.invert_yaxis()  # Down is positive
        axes = panel(
            figure,
            3,
            2,
            (3, 4),
            xlabel="Time (s)",
            title="Roll and pitch angles (deg)",
        )
        axes.plot(t, angles[:, 0], label="Roll angle (deg)")
        axes.plot(t, angles[:, 1], label="Pitch angle (deg)")
        legend(axes)
        axes = panel(
            figure, 3, 2, (5, 6), xlabel="Time (s)", title="Heading angle (deg)"
        )
        axes.plot(t, angles[:, 2], label="Yaw angle (deg)")
        legend(axes)

        figure = new(2, "Vessel velocities", (9, 9))
        axes = panel(figure, 3, 1, 1, xlabel="Time (s)", title="Speed (m/s)")
        axes.plot(t, np.hypot(nu[:, 0], nu[:, 1]))
        axes = panel(
            figure, 3, 1, 2, xlabel="Time (s)", title="Linear velocities (m/s)"
        )
        for i, name in enumerate(("u", "v", "w")):
            axes.plot(t, nu[:, i], label=f"{name} (m/s)")
        legend(axes)
        axes = panel(
            figure,
            3,
            1,
            3,
            xlabel="Time (s)",
            title="Angular velocities (deg/s)",
        )
        for i, name in enumerate(("p", "q", "r")):
            axes.plot(t, np.rad2deg(nu[:, 3 + i]), label=f"{name} (deg/s)")
        legend(axes)

        for number, field, name, title in (
            (
                3,
                "tau",
                "Control forces and moments",
                "Generalized control forces",
            ),
            (
                4,
                "tau_wave1",
                "First-order wave loads",
                "Generalized 1st-order wave-induced forces for\n"
                + sea_state(environment),
            ),
            (
                5,
                "tau_wave2",
                "Mean wave-drift loads",
                "Generalized 2nd-order mean wave-drift loads for\n"
                + sea_state(environment),
            ),
        ):
            figure = new(number, name, (10, 12))
            figure.suptitle(title)
            stack(figure, t, data[field].T, _DOF, legends=True)

        figure = new(6, "Wave spectrum and elevation", (10, 8))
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
