"""Propeller and wind-force examples of ``mssExamples``."""

from collections.abc import Mapping
from pathlib import Path

import numpy as np

from ..library.constants import mssConstants
from ..library.modeling import wageningen
from ..library.plotting import BLACK, BLUE, RED, Figure, figures, legend, panel
from ..library.wind import blendermann94, isherwood72


def exWageningen(PD: float = 1.4, AEAO: float = 0.65, z: int = 4) -> dict:
    """Thrust, torque and efficiency of a Wageningen B-series propeller.

    MATLAB documentation
    --------------------
    From ``mssExamples/exWageningen.m``:

    The script computes thrust and torque curves for a propeller using
    the Wageningen B-series data.

    The B-series propellers were designed and tested at the Netherlands Ship
    Model Basin in Wageningen. The open_water characteristics of 120
    propeller models of the B_series were tested at N.S.M.B. and analyzed
    with multiple polynomial regression analysis. The derived polynomials
    express the thrust and torque coefficients in terms of the number of
    blades, the blade area ratio, the pitch_diameter ratio, and the advance
    coefficient.

    Reference:
      Barnitsas, M.M., Ray, D. and Kinley, P. (1981).
      KT, KQ, and Efficiency Curves for the Wageningen B-Series Propellers
      http://deepblue.lib.umich.edu/handle/2027.42/3557

    Original author: Thor I. Fossen
    Date:      7 October 2018
    Revisions:
      18 June 2019 - added curve fitting of KT and KQ data
    """
    rho = mssConstants().rho_water
    D = 5.0

    Ja = -0.5 + 0.01 * np.arange(231)
    KT, KQ = np.array([wageningen(J, PD, AEAO, z) for J in Ja]).T
    useful = (KT > 0) & (KQ > 0) & (Ja > 0)
    eta = np.zeros(Ja.size)
    eta[useful] = Ja[useful] / (2 * np.pi) * (KT[useful] / KQ[useful])

    KT_0 = wageningen(0, PD, AEAO, z)[0]
    n = 0.1 * np.arange(101)  # rps
    T = rho * D**4 * KT_0 * n * np.abs(n)

    Jdata = 0.01 * np.arange(161)
    KTdata, KQdata = np.array([wageningen(J, PD, AEAO, z) for J in Jdata]).T
    return {
        "Ja": Ja,
        "KT": KT,
        "KQ": KQ,
        "eta": eta,
        "n": n,
        "T": T,
        "Jdata": Jdata,
        "KTdata": KTdata,
        "KQdata": KQdata,
        "alpha": np.polyfit(Jdata, KTdata, 1),  # KT = alpha[0] * Ja + alpha[1]
        "beta": np.polyfit(Jdata, KQdata, 1),
        "PD": PD,
        "AEAO": AEAO,
        "z": z,
    }


def exWindForce(V_rw: float = 20) -> dict:
    """Wind coefficients of Blendermann (1994) and Isherwood (1972).

    Return them over wind angles of 0 to 180 degrees under the two names.

    MATLAB documentation
    --------------------
    From ``mssExamples/exWindForce.m``:

    The script plots the wind coefficients using the Blendermann (1994) and
    Isherwood (1972) formulas for merchant ships.

    Dependencies:
               blendermann94.m
               isherwood72.m

    Original author: Thor I. Fossen
    Date:      2001-06-06
    Revisions:
      2004-06-06 - New values for A_T and A_L.
      2008-11-20 - Updated to include several new ships.
    """
    gamma_rw = np.deg2rad(np.arange(0, 181, 10.0))

    tau, CX, CY, CK, CN = blendermann94(
        gamma_rw, V_rw, AFw=160.7, ALw=434.8, sH=5.1, sL=1.48, Loa=55.0, vessel_no=13
    )
    first = {"tau_w": tau, "CX": CX, "CY": CY, "CK": CK, "CN": CN}

    tau, CX, CY, CN = isherwood72(
        gamma_rw,
        V_rw,
        Loa=100,
        B=30,
        ALw=900,
        AFw=300,
        A_SS=100,
        S=100,
        C=50,
        M=2,
    )
    second = {"tau_w": tau, "CX": CX, "CY": CY, "CK": 0 * CX, "CN": CN}
    return {"gamma_rw": gamma_rw, "blendermann94": first, "isherwood72": second}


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
