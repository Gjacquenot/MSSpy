"""RAO and wave-response examples of ``mssExamples``."""

from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from .._simulation import RandomSource
from ..hydro.vessels import loadVessel
from ..library.constants import mssConstants
from ..library.plotting import (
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
from ..library.wave_response import (
    spheroidRAO,
    waveForceRAO,
    waveInitialization,
    waveMotionRAO,
)


def exPlotRAO(headings: Sequence[float] = (0, 30, 60, 90, 120, 150, 180)) -> dict:
    """The motion and force RAOs of the Otter that MATLAB plots.

    ``headings`` are in degrees, as in ``plotRAO``. The amplitudes and unwrapped
    phases have the shape (6, frequencies, headings).

    MATLAB documentation
    --------------------
    From ``mssExamples/exPlotRAO.m``:

    Example plotting the Otter USV motion and force RAOs.
    Run exPlotRAO to plot the bundled 80 kg Otter dataset.

    Original author: Thor I. Fossen
    Date:      2026-10-26
    Revisions:
    """
    vessel = loadVessel("otter_80kg.mat")
    available = np.rad2deg(np.ravel(vessel["headings"]))
    columns = []
    for heading in headings:
        distance = np.abs(np.mod(available - heading + 180, 360) - 180)
        if distance.min() > 1e-6:
            raise ValueError(f"Heading {heading} deg is not in vessel['headings']")
        columns.append(int(np.argmin(distance)))

    out = {"headings": np.deg2rad(headings)}
    for kind in ("motionRAO", "forceRAO"):
        rao = vessel[kind]
        amp, phase = [], []
        for dof in range(6):
            values = [np.asarray(rao[key][dof]) for key in ("amp", "phase")]
            values = [v[:, :, 0] if v.ndim == 3 else v for v in values]
            amp.append(values[0][:, columns])
            phase.append(np.unwrap(values[1], axis=0)[:, columns])
        out[kind] = {
            "w": np.ravel(rao["w"]),
            "amp": np.array(amp),
            "phase": np.array(phase),
        }
    return out


def _environment(
    Hs: float, w0: float, spectrumType: str, spreadingFlag: bool, numFreqIntervals: int
) -> dict:
    return {
        "Hs": Hs,
        "w0": w0,
        "spectrumType": spectrumType,
        "spreadingFlag": spreadingFlag,
        "numFreqIntervals": numFreqIntervals,
        "numDirections": 24,
    }


def exWaveForceRAO(
    matFile: str = "supply.mat",
    spectrumType: str = "JONSWAP",
    spreadingFlag: bool = False,
    Hs: float = 3,
    w0: float = 0.8,
    beta_wave: float = np.deg2rad(140),
    T_final: float = 100,
    *,
    rng: RandomSource | None = None,
) -> dict:
    """Time series of the 1st-order wave loads on a ship at 5 m/s.

    The keywords are the choices of the MATLAB dialog. ``matFile`` may be
    "AUV_FUNCTION" for the RAOs of a submerged spheroid.

    MATLAB documentation
    --------------------
    From ``mssExamples/exWaveForceRAO.m``:

    This function computes the 6-DOF generalized 1st-order wave forces,
    tau_wave1, on a marine craft  using different wave spectra
    (Modified Pierson-Moskowitz, JONSWAP, and Torsethaugen) and Response
    Amplitude Operators (RAOs); see Fossen (2027, Chapter 10.2).
    The real and imaginary parts of the RAO tables are interpolated in
    frequency and varying wave directions to compute the RAO amplitudes and
    phases. This approach avoids unwrapping problems and interpolation
    issues in RAO phase angles.

    Reference:
      Fossen, T. I. (2027). Handbook of Marine Craft Hydrodynamics and Motion
      Control, 3rd ed., John Wiley & Sons Ltd., Chichester, UK.

    Original author: Thor I. Fossen
    Date:      2024-07-15
    Revisions:
       2025-10-21 RAO interpolations and look-up tables are evaluated at a
                  maximum rate of 10 Hz.
       2025-11-12 Added spheroid-shaped AUV with analytical RAO computations.
       2026-05-14 Added spectrum parameters to GUI.
       2026-08-24 Corrected plotting scale for roll, pitch, and yaw moments.
       2026-10-03 Removed unnecessary initial-transient truncation.
                  Added the Capytaine test ship to the GUI.
       2026-10-04 Handle closing the options dialog without deleting its controls.
       2026-10-26 Retain encounter-phase history and correct the FPSO filename.
    """
    rng = np.random.default_rng(1) if rng is None else rng
    if matFile == "AUV_FUNCTION":
        vessel = {"main": {"g": mssConstants().g}}
        vessel = spheroidRAO(vessel, 1.2, 0.3, 5.0, True)
    else:
        vessel = loadVessel(matFile)
    environment = _environment(Hs, w0, spectrumType, spreadingFlag, 100)
    environment, waveModel = waveInitialization(vessel, environment, rng=rng)

    h, update_period = 0.02, 0.1
    t = h * np.arange(int(np.floor(T_final / h + 1e-9)) + 1)
    tau_wave1, waveElevation = np.zeros((t.size, 6)), np.zeros(t.size)
    next_time = 0.0
    for i, time in enumerate(t):
        U = 5.0
        psi = np.deg2rad(np.sin(0.1 * time))
        if time >= next_time:
            tau, elevation, waveModel = waveForceRAO(time, waveModel, U, psi, beta_wave)
            next_time += update_period
        tau_wave1[i], waveElevation[i] = tau, elevation
    return {
        "t": t,
        "tau_wave1": tau_wave1,
        "waveElevation": waveElevation,
        "S_M": environment["S_M"],
        "Omega": environment["Omega"],
        "mu": environment["mu"],
        "spectrumType": spectrumType,
        "spreadingFlag": spreadingFlag,
        "Hs": Hs,
        "w0": w0,
        "beta_wave": beta_wave,
    }


def exWaveMotionRAO(
    matFile: str = "supply.mat",
    spectrumType: str = "Modified PM",
    spreadingFlag: bool = False,
    Hs: float = 10,
    Tz: float = 10,
    beta_wave: float = np.deg2rad(140),
    T_final: float = 200,
    *,
    rng: RandomSource | None = None,
) -> dict:
    """Time series of the wave-frequency motions of a ship at 5 m/s.

    MATLAB documentation
    --------------------
    From ``mssExamples/exWaveMotionRAO.m``:

    This function computes the wave elevation and the wave-frequency (WF)
    motion, eta_w, nu_w, and nu_dot_w on a marine craft  using different
    wave spectra (Modified Pierson-Moskowitz, JONSWAP, and Torsethaugen) and
    Response  Amplitude Operators (RAOs); see Fossen (2027, Chapters 10.2.1
    and 10.2.3). The total motion is:

      y_eta   = eta + eta_w
      y_nu    = nu  + nu_w
      y_nudot = nudot + nudot_w

    where eta, nu, and nudot are the low-frequency (LF) ship model components.
    The real and imaginary parts of the RAO tables are interpolated in
    frequency and varying wave directions to compute the RAO amplitudes and
    phases. This approach avoids unwrapping problems and interpolation issues
    in RAO phase angles.

    Reference:
      Fossen, T. I. (2027). Handbook of Marine Craft Hydrodynamics and Motion
      Control, 3rd ed., John Wiley & Sons Ltd., Chichester, UK.

    Original author: Thor I. Fossen
    Date:      2024-07-06
    Revisions:
       2025-10-21 RAO interpolations and look-up tables are evaluated at a
                  maximum rate of 10 Hz.
       2026-10-03 Removed unnecessary initial-transient truncation.
       2026-10-04 Handle closing the options dialog without deleting its controls.
    """
    rng = np.random.default_rng(1) if rng is None else rng
    vessel = loadVessel(matFile)
    w0 = 2 * np.pi / (Tz / 0.710)  # peak frequency from the zero-crossing period
    environment = _environment(Hs, w0, spectrumType, spreadingFlag, 60)
    environment, waveModel = waveInitialization(vessel, environment, "motion", rng=rng)

    h, update_period = 0.02, 0.1
    t = h * np.arange(int(np.floor(T_final / h + 1e-9)) + 1)
    eta_WF, nu_WF = np.zeros((t.size, 6)), np.zeros((t.size, 6))
    nudot_WF, waveElevation = np.zeros((t.size, 6)), np.zeros(t.size)
    next_time = 0.0
    for i, time in enumerate(t):
        U = 5.0
        psi = np.deg2rad(np.sin(0.1 * time))
        if time >= next_time:
            eta, nu, nudot, elevation, waveModel = waveMotionRAO(
                time, waveModel, U, psi, beta_wave
            )
            next_time += update_period
        eta_WF[i], nu_WF[i], nudot_WF[i] = eta, nu, nudot
        waveElevation[i] = elevation
    return {
        "t": t,
        "eta_WF": eta_WF,
        "nu_WF": nu_WF,
        "nudot_WF": nudot_WF,
        "waveElevation": waveElevation,
        "S_M": environment["S_M"],
        "Omega": environment["Omega"],
        "mu": environment["mu"],
        "spectrumType": spectrumType,
        "spreadingFlag": spreadingFlag,
        "Hs": Hs,
        "w0": w0,
        "beta_wave": beta_wave,
    }


Array = NDArray[np.float64]

_DOF = ("Surge", "Sway", "Heave", "Roll", "Pitch", "Yaw")


def plotExPlotRAO(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Plot the motion (figures 1, 2) and force RAOs (3, 4) of ``exPlotRAO``.

    MATLAB documentation
    --------------------
    From ``HYDRO/plotRAO.m``:

    Function for plotting motion and force RAOs. For a list of available MSS
    vessel names with MAT-files containing the structure 'vessel', run

      mssCraft

    Example calls:
      load 'supply' vessel
      plotRAO(vessel)                     % Default: [0 30 60 90], colored lines
      plotRAO(vessel,[0 30 60 90])        % Selected headings, colored lines
      plotRAO(vessel,[0 30 60 90],false)  % Same as the default
      plotRAO(vessel,0:30:180,true)       % Seven headings, black-and-white lines
      plotRAO(vessel,[],true)             % Default headings, black-and-white lines

    headings is a vector in degrees, matched to vessel.headings (radians).
    Requested headings must be present in the dataset; no interpolation is used.
    Omitted or empty headings defaults to [0 30 60 90]. blackWhite is an
    optional logical or 0/1 flag and defaults to false (colored lines).
    Figures 1 and 2 show motion RAOs; figures 3 and 4 show force RAOs.
    An optional four-element cell array specifies target figures. An empty
    cell skips the corresponding plot.
    Each figure has three rows (one per DOF), with amplitude on the left
    and phase on the right. The first speed case is used.

    Original author: Thor I. Fossen
    Date:      2026-10-27
    Revisions:
    """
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
