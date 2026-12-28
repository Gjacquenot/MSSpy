"""The demos of the FDI toolbox: heave of the FPSO, identified from its data."""

import numpy as np

from ..hydro.vessels import loadVessel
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
    """``FDIRadMod`` with the infinite-frequency added mass known."""
    return _demo(1)


def Demo_FDIRadMod_NA() -> dict:
    """``FDIRadMod`` without it, so that ``Ainf_hat`` is estimated."""
    return _demo(0)
