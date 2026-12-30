"""The demos of the FDI toolbox: heave of the FPSO, identified from its data."""

from collections.abc import Mapping
from pathlib import Path

import numpy as np

from ..hydro.vessels import loadVessel
from ..library.plotting import Figure
from .plots import plotFDIRadMod
from .radiation import FDIRadMod


def _demo(AinfFlag: int) -> dict:
    vessel = loadVessel("fpso.mat")
    freqs = np.ravel(vessel["freqs"])
    W = freqs[:-1]  # the last entry holds the infinite-frequency added mass
    A = np.asarray(vessel["A"])[2, 2, :-1]
    B = np.asarray(vessel["B"])[2, 2, :-1]
    Ainf = vessel["A"][2, 2, -1] if AinfFlag else 0.0
    opt = {"OrdMax": 20, "AinfFlag": AinfFlag, "Method": 2, "Iterations": 20}
    Krad, Ainf_hat = FDIRadMod(W, A, Ainf, B, opt)
    return {"W": W, "A": A, "B": B, "Krad": Krad, "Ainf_hat": Ainf_hat}


def Demo_FDIRadMod_WA() -> dict:
    """``FDIRadMod`` with the infinite-frequency added mass known.

    MATLAB documentation
    --------------------
    From ``FDI_TOOLBOX/Demo_FDIRadMod_WA.m``:

    Demo: example use of frequency-domain identification of radiation models
    of marine structures based on hydrodynamic data including
    infinite-frequency added mass.

    Created by Tristan Perez (tristan.perez@ntnu.no)
    Date 2009/9/1, Trondheim, Norway.
    Revision:
    """
    return _demo(1)


def Demo_FDIRadMod_NA() -> dict:
    """``FDIRadMod`` without it, so that ``Ainf_hat`` is estimated.

    MATLAB documentation
    --------------------
    From ``FDI_TOOLBOX/Demo_FDIRadMod_NA.m``:

    Demo: example use of frequency-domain identification of radiation models
    of marine structures based on hydrodynamic data without using the
    infinite-frequency added mass.

    Created by Tristan Perez (tristan.perez@ntnu.no)
    Date 2009/9/1, Trondheim, Norway.
    Revision:
    """
    return _demo(0)


def plotDemo_FDIRadMod_WA(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Plot the model of ``Demo_FDIRadMod_WA`` against the data (figure 102)."""
    return _plot(data, 1, basename, display)


def plotDemo_FDIRadMod_NA(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Plot the model of ``Demo_FDIRadMod_NA`` (figures 102 and 103)."""
    return _plot(data, 0, basename, display)


def _plot(
    data: Mapping, AinfFlag: int, basename: str | Path | None, display: bool
) -> dict[int, Figure]:
    return plotFDIRadMod(
        data["W"],
        data["A"],
        data["B"],
        data["Krad"],
        data["Ainf_hat"],
        {"AinfFlag": AinfFlag},
        (3, 3),
        basename=basename,
        display=display,
    )
