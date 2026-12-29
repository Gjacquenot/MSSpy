"""Figures of the analysis examples, as in ``mssExamples``."""

from collections.abc import Mapping
from pathlib import Path

import numpy as np

from .._figures import BLACK, BLUE, RED, Figure, figures, legend, panel


def plotExFFT(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Plot the spectra of ``exFFT``, normalised to their peak in figure 1."""
    M = 600  # number of frequencies shown
    w, P1 = data["w"][:M], data["P1"][:, :M]
    with figures(basename, display) as new:
        figure = new(1, "Fast Fourier transform", (9, 7))
        axes = panel(
            figure,
            2,
            1,
            1,
            xlabel="Frequency (rad/s)",
            title="Normalized wave spectrum in the frequency domain",
        )
        axes.plot(w, P1[0] / P1[0].max(), label="FFT of the time series")
        axes.plot(data["wout"], data["mag"] / data["mag"].max(), label="Wave spectrum")
        legend(axes)
        axes = panel(
            figure,
            2,
            1,
            2,
            xlabel="Frequency (rad/s)",
            title="Normalized sinusoidal in the frequency domain",
        )
        axes.plot(w, P1[1])
    return new.figures


def plotExLinspec(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Plot the three wave spectra of ``exLinspec`` and their linear fits.

    All three panels are drawn; in MATLAB the ``clf`` inside ``waveSpectrum``
    leaves only the last one.
    """
    with figures(basename, display) as new:
        figure = new(1, "Linear wave spectrum", (9, 10))
        for row, (key, name) in enumerate(
            (
                ("PM", "Modified PM"),
                ("JONSWAP", "JONSWAP"),
                ("Torsethaugen", "Torsethaugen"),
            )
        ):
            axes = panel(
                figure,
                3,
                1,
                row + 1,
                xlabel=r"$\omega$ (rad/s)",
                ylabel=r"$S(\omega)$ (m$^2$ s)",
            )
            axes.plot(data["w"], data["S_" + key], label=f"{name} spectrum")
            axes.plot(data["w"], data["P_" + key], label="Linear approximation")
            legend(axes)
    return new.figures


def plotExMDS(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Plot the step responses of the mass-damper-spring systems of ``exMDS``."""
    with figures(basename, display) as new:
        figure = new(1, "Mass-damper-spring", (9, 7))
        for row in (1, 2):
            axes = panel(figure, 2, 1, row, xlabel="Time (s)", title="Step response")
            t, y, zeta = data[f"t{row}"], data[f"y{row}"], data[f"zeta{row}"]
            for response, z in zip(y, zeta, strict=True):
                axes.plot(t, response, label=rf"$\zeta$ = {z:.1f}")
            legend(axes)
    return new.figures


def plotExMSI(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Plot the motion sickness incidence of ``exMSI`` (O'Hanlon and ISO 2631)."""
    hours = ("30 MIN", "1 HR", "2 HRS", "4 HRS", "8 HRS")
    with figures(basename, display) as new:
        figure = new(1, "O'Hanlon and McCauley MSI", (9, 6))
        axes = panel(
            figure,
            1,
            1,
            1,
            xlabel=r"Frequency of encounter $\omega_e$ (rad/s)",
            ylabel="MSI (%)",
            title="Persons that become seasick during a 2 hours voyage",
        )
        for msi, a_z, marker in zip(data["msi"], data["a_z"], "xodhsv", strict=True):
            label = f"$a_z$ = {a_z:g} (m/s$^2$)"
            axes.plot(data["w_e"], msi, marker=marker, label=label)
        axes.legend(loc="upper left")

        figure = new(2, "ISO 2631 MSI", (9, 6))
        axes = panel(
            figure,
            1,
            1,
            1,
            xlabel=r"Frequency of encounter $\omega_e$ (rad/s)",
            ylabel=r"$a_z$ (m/s$^2$)",
            title="ISO 2631 Motion Sickness Incidence (MSI)",
        )
        for a_z, name, marker in zip(data["iso_a_z"], hours, "^*dso", strict=True):
            axes.plot(data["iso_w_e"], a_z, marker=marker, label="ISO " + name)
        legend(axes)
    return new.figures


def plotExNomoto(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Bode plots of the first- and second-order Nomoto models of ``exNomoto``."""
    w = data["w"]
    with figures(basename, display) as new:
        figure = new(1, "Nomoto models", (9, 11))
        for ship, name in enumerate(("Mariner-class cargo vessel", "Tanker")):
            gain = panel(figure, 4, 1, 2 * ship + 1, ylabel="Gain (dB)", title=name)
            phase = panel(figure, 4, 1, 2 * ship + 2, ylabel="Phase (deg)")
            for order, style, color, label in (
                (1, "--", BLUE, "1st-order model"),
                (2, "-", RED, "2nd-order model"),
            ):
                H, angle = data[f"H{order}"][ship], data[f"phase{order}"][ship]
                gain.semilogx(
                    w, 20 * np.log10(np.abs(H)), style, color=color, label=label
                )
                phase.semilogx(w, np.rad2deg(angle), style, color=color, label=label)
            legend(gain)
            legend(phase)
        phase.set_xlabel("Frequency (rad/s)")
    return new.figures


def plotExResonance(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Plot the resonance amplitudes in heave, roll and pitch of ``exResonance``."""
    wr, zeta, omega = data["wr"], data["zeta"], data["omega_n"]
    with figures(basename, display) as new:
        figure = new(1, "Resonance", (10, 6))
        axes = panel(
            figure,
            1,
            1,
            1,
            xlabel="$w_e/w_n$",
            title="Amplitude = $w_i^2 / (Z_m w_e)$",
        )
        for name, style, width, color, label, dof in (
            ("heave", "-.", 2, BLUE, "Heave", 0),
            ("roll", "-", 2, RED, "Roll", 1),
            ("roll_double", "-", 1, RED, "Roll", 1),
            ("pitch", ":", 2, BLACK, "Pitch", 2),
        ):
            z = zeta[dof] * (2 if name == "roll_double" else 1)
            text = f"{label}: damping {z:.2f}, nat. frequency {omega[dof]:.2f}"
            axes.plot(wr, data[name], style, linewidth=width, color=color, label=text)
        legend(axes)
    return new.figures
