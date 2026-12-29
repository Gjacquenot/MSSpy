"""Plots of the Eelume simulation, as in MSS ``CRAFT/SNAKE/SIMeelume.m``."""

from collections.abc import Mapping
from pathlib import Path

import numpy as np

from ..craft.snake import eelume
from ..library.kinematics import q2euler
from ._figures import Figure, figures, legend, panel

_VELOCITIES = ("Surge (m/s)", "Sway (m/s)", "Heave (m/s)")
_VELOCITIES += ("Roll rate (deg/s)", "Pitch rate (deg/s)", "Yaw rate (deg/s)")


def plotSIMeelume(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Plot the base motion, trajectory, orientation and joints of the robot."""
    t, state = data["time"], data["state"]
    kc = eelume()
    idx, n = kc["index"], kc["n_joints"]
    nu_b = state[:, :6].copy()
    nu_b[:, 3:] = np.rad2deg(nu_b[:, 3:])
    theta_dot = state[:, idx["jointRate"]]
    pos_b = state[:, idx["position"]]
    theta = state[:, idx["jointAngle"]]
    rows = (n + 1) // 2

    with figures(basename, display) as new:
        figure = new(1, "Eelume base velocity", (11, 9))
        for j, label in enumerate(_VELOCITIES):
            axes = panel(figure, 3, 2, j + 1, xlabel="Time (s)", ylabel=label)
            axes.plot(t, nu_b[:, j])
            if j == 2:  # w is positive downwards
                axes.invert_yaxis()

        figure = new(2, "Eelume joint rates", (11, 2.5 * rows + 1))
        for j in range(n):
            axes = panel(
                figure,
                rows,
                2,
                j + 1,
                xlabel="Time (s)",
                ylabel=f"Joint {j + 1} (rad/s)",
            )
            axes.plot(t, theta_dot[:, j])

        figure = new(3, "Eelume base position", (9, 9))
        for j, label in enumerate(("North (m)", "East (m)", "Down (m)")):
            axes = panel(figure, 3, 1, j + 1, xlabel="Time (s)", ylabel=label)
            axes.plot(t, pos_b[:, j], label="Actual")
            axes.plot(t, data["positionReference"][:, j], label="Desired")
        axes.invert_yaxis()  # the last panel is Down
        legend(axes)

        figure = new(4, "Eelume base trajectory", (8, 11))
        axes = panel(figure, 2, 1, 1, xlabel="East (m)", ylabel="North (m)")
        axes.plot(pos_b[:, 1], pos_b[:, 0])
        axes.set_aspect("equal", adjustable="datalim")
        axes = figure.add_subplot(2, 1, 2, projection="3d")
        axes.plot(pos_b[:, 1], pos_b[:, 0], pos_b[:, 2])
        axes.set(xlabel="East (m)", ylabel="North (m)", zlabel="Down (m)")
        axes.invert_zaxis()
        axes.view_init(elev=30, azim=-115)  # MATLAB view(-25, 30)

        # Euler angles for display; the dynamics use quaternions
        actual = np.array([q2euler(q) for q in state[:, idx["quaternion"]]])
        desired = np.array([q2euler(q) for q in data["quaternionReference"]])
        figure = new(5, "Eelume base orientation", (9, 9))
        for j, label in enumerate(("Roll (rad)", "Pitch (rad)", "Yaw (rad)")):
            axes = panel(figure, 3, 1, j + 1, xlabel="Time (s)", ylabel=label)
            axes.plot(t, actual[:, j], label="Actual")
            axes.plot(t, desired[:, j], label="Desired")
        legend(axes)

        figure = new(6, "Eelume joint angles", (11, 2.5 * rows + 1))
        for j in range(n):
            axes = panel(
                figure,
                rows,
                2,
                j + 1,
                xlabel="Time (s)",
                ylabel=f"Joint {j + 1} (rad)",
            )
            axes.plot(t, theta[:, j], label="Actual")
            axes.plot(t, data["jointReference"][:, j], label="Desired")
        legend(axes)
    return new.figures
