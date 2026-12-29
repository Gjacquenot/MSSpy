"""Figures of the demos, as in ``mssDemos``."""

from collections.abc import Mapping
from pathlib import Path

import numpy as np

from .._figures import BLUE, RED, Figure, figures, legend, panel


def plotKinDemo(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Plot the quaternion and Euler angle kinematics of ``KinDemo``."""
    t, qdata, xdata = data["t"], data["qdata"], data["xdata"]
    quaternion = (r"$\eta$", r"$\epsilon_1$", r"$\epsilon_2$", r"$\epsilon_3$")
    angles = (r"$\phi$", r"$\theta$", r"$\psi$")
    panels = (
        (qdata[:, :4], quaternion, "Unit quaternion q from ODE", None),
        (np.rad2deg(qdata[:, 4:7]), angles, r"$[\phi,\theta,\psi]$ = q2euler(q)",
         "deg"),
        (xdata[:, :4], quaternion, r"q = euler2q($\phi,\theta,\psi$)", None),
        (np.rad2deg(xdata[:, 4:7]), angles,
         r"Euler angles $\phi,\theta$ and $\psi$ from ODE", "deg"),
    )  # fmt: skip
    with figures(basename, display) as new:
        figure = new(1, "Kinematics demo", (11, 8))
        for index, (values, names, title, unit) in enumerate(panels):
            axes = panel(figure, 2, 2, index + 1, xlabel="Time (s)", title=title)
            if unit:
                axes.set_ylabel(unit)
            axes.plot(t, values, label=names)
            legend(axes)
    return new.figures


def plotStabDemo(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Plot the path, yaw rate and yaw angle of ``StabDemo``."""
    kind = (
        "Straight-line stability",
        "Directional stability (critically damped)",
        "Directional stability (underdamped)",
        "Positional motion stability",
    )[data["maneuver"] - 1]
    t, x = data["t"], data["x"]
    with figures(basename, display) as new:
        figure = new(1, "Stability demo", (10, 8))
        axes = panel(figure, 2, 2, (1, 2), title=f"XY-Plot: {kind}")
        axes.set(xlabel="x (m)", ylabel="y (m)")
        axes.plot(x, data["y"], color=BLUE)
        axes.plot(x, np.zeros(x.size), color=RED)
        for index, (values, title) in enumerate(
            ((data["r"], "r (deg/s)"), (data["psi"], r"$\psi$ (deg)")), 3
        ):
            axes = panel(figure, 2, 2, index, xlabel="Time (s)", title=title)
            axes.plot(t, np.rad2deg(values))
    return new.figures


def plotWaveDemo(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Plot the normalised wave spectra of ``WaveDemo``."""
    w, scale = data["w"], data["To"] * data["Hs"] ** 2
    with figures(basename, display) as new:
        figure = new(1, "Wave spectrum demo", (10, 6))
        axes = panel(
            figure,
            1,
            1,
            1,
            xlabel=r"$\omega$ (rad/s)",
            title=r"$S(\omega)/(H_s^2 T_0)$",
        )
        for key, style, marker, label in (
            ("S1", "-", "*", "Modified Pierson-Moskowitz"),
            ("S2", "-", None, r"JONSWAP for $\gamma$ = 3.3"),
            ("S3", "-.", None, r"JONSWAP for $\gamma$ = 2.0"),
            ("S4", "-", "o", "Torsethaugen"),
        ):
            axes.plot(w, data[key] / scale, style, marker=marker, label=label)
        legend(axes)
    return new.figures
