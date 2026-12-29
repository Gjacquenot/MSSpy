"""Figures of the wind and propeller examples, as in ``mssExamples``."""

from collections.abc import Mapping
from pathlib import Path

import numpy as np

from .._figures import BLACK, BLUE, RED, Figure, figures, legend, panel


def plotExWindForce(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Plot the wind coefficients of Blendermann and Isherwood (``exWindForce``)."""
    gam_deg = np.rad2deg(data["gamma_rw"])
    with figures(basename, display) as new:
        for number, key, name in (
            (1, "blendermann94", "Blendermann (1994)"),
            (2, "isherwood72", "Isherwood (1972)"),
        ):
            figure = new(number, f"{name} wind coefficients", (11, 8))
            figure.suptitle(f"{name} Wind Coefficients")
            for index, coefficient in enumerate(("CX", "CY", "CK", "CN")):
                values = data[key][coefficient]
                axes = panel(figure, 2, 2, index + 1)
                axes.set_xlabel(r"Angle of wind $\gamma_w$ (deg) relative bow")
                axes.plot(gam_deg, values, color=BLUE, label=coefficient)
                axes.plot(gam_deg, values, "*", color=RED)
                axes.set_xlim(0, 180)
                axes.set_xticks(range(0, 181, 30))
                axes.legend(loc="best")
    return new.figures


def plotExWageningen(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Plot the open-water curves and the thrust of ``exWageningen``."""
    Ja, eta, J = data["Ja"], data["eta"], data["Jdata"]
    title = (
        f"Wageningen B-series propeller with {data['z']} blades and "
        f"P/D = {data['PD']:g}, AE/AO = {data['AEAO']:g}"
    )
    with figures(basename, display) as new:
        figure = new(1, "Wageningen propeller", (10, 8))
        axes = panel(figure, 2, 1, 1, xlabel="$J_a$ - Advance coefficient", title=title)
        axes.plot(Ja, data["KT"], color=BLACK, label="$K_T$")
        axes.plot(Ja, 10 * data["KQ"], "-.", color=RED, label="10 $K_Q$")
        positive = eta > 0
        axes.plot(Ja[positive], eta[positive], ":", color=BLUE, label=r"$\eta_0$")
        alpha, beta = data["alpha"], data["beta"]
        axes.plot(J, alpha[0] * J + alpha[1], color=BLACK, label="Linear $K_T$")
        axes.plot(J, 10 * (beta[0] * J + beta[1]), color=RED, label="Linear 10 $K_Q$")
        legend(axes)
        axes = panel(
            figure,
            2,
            1,
            2,
            xlabel="Propeller (RPM)",
            ylabel="Thrust T (kN)",
            title="Thrust in kN vs. propeller RPM",
        )
        axes.plot(data["n"] * 60, data["T"] / 1000, color=BLACK)
    return new.figures
