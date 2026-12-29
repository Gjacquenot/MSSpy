"""Figures of the wave examples, as in ``mssExamples``."""

from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from .._figures import (
    BLACK,
    BLUE,
    GREEN,
    RED,
    Axes,
    Figure,
    figures,
    legend,
    panel,
    sea_state,
)

Array = NDArray[np.float64]

_DOF = ("Surge", "Sway", "Heave", "Roll", "Pitch", "Yaw")


def plotExPlotRAO(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Plot the motion (figures 1, 2) and force RAOs (3, 4) of ``exPlotRAO``."""
    headings = np.rad2deg(data["headings"])
    with figures(basename, display) as new:
        for number in range(1, 5):
            key = "motionRAO" if number <= 2 else "forceRAO"
            kind = "Motion" if number <= 2 else "Force"
            rao = data[key]
            first = 0 if number % 2 else 3
            figure = new(number, f"{kind} RAOs, DOFs {first + 1}-{first + 3}", (11, 10))
            for row in range(3):
                dof = first + row
                amplitude = rao["amp"][dof]
                if kind == "Motion":
                    unit = "m" if dof < 3 else "deg"
                    if dof >= 3:
                        amplitude = np.rad2deg(amplitude)
                else:
                    unit = "N" if dof < 3 else "Nm"
                phase = np.rad2deg(np.unwrap(rao["phase"][dof], axis=0))
                name = f"{_DOF[dof]} {kind} RAO"
                for column, (values, title) in enumerate(
                    (
                        (amplitude, f"{name} - Amplitude ({unit})"),
                        (phase, f"{name} - Phase (deg)"),
                    )
                ):
                    axes = panel(figure, 3, 2, 2 * row + column + 1, title=title)
                    axes.set_xlabel("Frequency (rad/s)")
                    for i, (heading, marker) in enumerate(
                        zip(headings, "*o<xsd^", strict=True)
                    ):
                        axes.plot(
                            rao["w"],
                            values[:, i],
                            marker=marker,
                            markersize=3,
                            linewidth=1,
                            label=f"{heading:.0f} deg",
                        )
                    if row == 0 and column == 1:
                        axes.legend(loc="best", fontsize=8, ncols=2)
    return new.figures


def _spectrum(axes: Axes, data: Mapping, directions: list[tuple] | None) -> None:
    """Draw the spectrum, for three directions when the waves are spread."""
    Omega, S_M, w0 = data["Omega"], data["S_M"], data["w0"]
    if data["spreadingFlag"]:
        for index, color, marker, label in directions:
            axes.plot(
                Omega,
                S_M[:, index],
                color=color,
                marker=marker,
                markersize=4,
                label=label,
            )
    else:
        axes.plot(Omega, S_M[:, 0], color=BLUE, label=r"$S(\omega)$")
    axes.plot(
        [w0, w0],
        [S_M.min(), S_M.max()],
        "-.",
        color=RED,
        label=rf"$\omega_0$ = {w0:g} rad/s",
    )
    legend(axes)
    axes.set(
        xlabel="Omega (rad/s)",
        ylabel=r"m$^2$ s",
        title=f"{data['spectrumType']} spectrum",
    )


def _directions(data: Mapping, labels: Sequence[str] | None) -> list[tuple]:
    """The three directions that MATLAB draws, with their styles."""
    n = len(data["mu"])
    indices = (n // 2 - 1, n // 4 - 1, n - 1)
    if labels is None:
        labels = [rf"$\mu$ = {np.rad2deg(data['mu'][i]):.1f} deg" for i in indices]
    return list(zip(indices, (BLUE, BLACK, GREEN), (">", "o", None), labels,
                    strict=True))  # fmt: skip


def _components(figure: Figure, t: Array, values: Array, labels: Sequence[str]) -> None:
    """One row per degree of freedom."""
    for dof, label in enumerate(labels):
        axes = panel(figure, len(labels), 1, dof + 1)
        axes.plot(t, values[:, dof], label=label)
        legend(axes)
    axes.set_xlabel("Time (s)")


def plotExWaveForceRAO(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Plot the spectrum, elevation and wave forces of ``exWaveForceRAO``."""
    t = data["t"]
    with figures(basename, display) as new:
        figure = new(1, "Wave spectrum and elevation", (10, 7))
        directions = _directions(data, None) if data["spreadingFlag"] else None
        _spectrum(panel(figure, 2, 1, 1), data, directions)
        axes = panel(
            figure,
            2,
            1,
            2,
            xlabel="Time (s)",
            ylabel="m",
            title=f"Wave elevation for {sea_state(data)}",
        )
        axes.plot(t, data["waveElevation"], color=BLUE)

        figure = new(2, "Wave forces", (10, 11))
        figure.suptitle(f"1st-order wave-induced forces for {sea_state(data)}")
        labels = ("Surge (N)", "Sway (N)", "Heave (N)")
        labels += ("Roll (Nm)", "Pitch (Nm)", "Yaw (Nm)")
        _components(figure, t, data["tau_wave1"], labels)
    return new.figures


def plotExWaveMotionRAO(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Plot the spectrum and wave-frequency motion of ``exWaveMotionRAO``."""
    t = data["t"]
    sea = (
        rf"$\beta_{{wave}}$ = {np.rad2deg(data['beta_wave']):g}° and "
        rf"$H_s$ = {data['Hs']:g} m"
    )
    scale = np.array([1, 1, 1, 180 / np.pi, 180 / np.pi, 180 / np.pi])
    with figures(basename, display) as new:
        figure = new(1, "Wave spectrum and elevation", (10, 7))
        labels = [rf"$\mu$ = {angle} deg" for angle in (0, 45, 90)]
        directions = _directions(data, labels) if data["spreadingFlag"] else None
        _spectrum(panel(figure, 2, 1, 1), data, directions)
        axes = panel(
            figure,
            2,
            1,
            2,
            xlabel="Time (s)",
            ylabel="m",
            title=f"Wave elevation for wave direction {sea}",
        )
        axes.plot(t, data["waveElevation"], color=BLUE)

        positions = ("x-position (m)", "y-position (m)", "z-position (m)")
        positions += ("Roll angle (deg)", "Pitch angle (deg)", "Yaw angle (deg)")
        velocities = ("Surge velocity (m/s)", "Sway velocity (m/s)")
        velocities += ("Heave velocity (m/s)", "Roll rate (deg/s)")
        velocities += ("Pitch rate (deg/s)", "Yaw rate (deg/s)")
        for number, key, labels, title in (
            (2, "eta_WF", positions, "Wave-frequency positions and Euler angles"),
            (3, "nu_WF", velocities, "Wave-frequency velocities"),
        ):
            figure = new(number, title, (10, 11))
            figure.suptitle(f"{title} for {sea}")
            _components(figure, t, data[key] * scale, labels)
            figure.axes[2].invert_yaxis()  # z and w are positive downwards
    return new.figures
