"""State-space radiation models of a vessel, ported from ``vessel2ss.m``."""

from collections.abc import Mapping

import numpy as np
from numpy.typing import NDArray

from ..fdi.radiation import FDIRadMod

Array = NDArray[np.float64]

# independent elements with starboard-port symmetry, 0-based
ELEMENTS_WAMIT = (
    (0, 0), (0, 2), (0, 4), (1, 1), (1, 3), (1, 5),
    (2, 2), (2, 4), (3, 3), (3, 5), (4, 4), (5, 5),
)  # fmt: skip
ELEMENTS_VERES = (
    (0, 0), (1, 1), (1, 3), (1, 5), (2, 2),
    (2, 4), (3, 3), (3, 5), (4, 4), (5, 5),
)  # fmt: skip


def _tf2ss(num: Array, den: Array) -> tuple[Array, Array, Array]:
    """Controllable canonical form, as MATLAB ``tf2ss`` returns it."""
    num, den = num / den[0], den / den[0]
    n = den.size - 1
    A = np.eye(n, k=-1)
    A[0] = -den[1:]
    B = np.eye(n, 1)
    C = (num[1:] - num[0] * den[1:])[None, :]
    return A, B, C


def _check_frequencies(freqs: Array, wamit: bool) -> None:
    if (freqs[0] == 0) != wamit:
        raise ValueError("WAMIT frequencies must start at 0 and end at 10")
    if freqs[0] < 0.1 and not wamit:
        raise ValueError("VERES frequencies must be at least 0.1 rad/s")
    if freqs[0] < 0 or freqs[-1] > 10:
        raise ValueError("frequencies must be between 0 and 10 rad/s")


def vessel2ss(
    vessel: Mapping,
    *,
    wmin: float | None = None,
    wmax: float | None = None,
    selections: Mapping[tuple[int, int], Mapping] | None = None,
) -> dict:
    """Return the state-space radiation models of an MSS ``vessel``.

    The data is from WAMIT when the last frequency is 10, which then stands for
    infinity, and from VERES otherwise. ``wmin`` and ``wmax`` limit the fitted
    frequencies of all elements. ``selections[i, j]`` gives the keyword
    arguments of :func:`~msspy.fdi.radiation.FDIRadMod` (``wmin``,
    ``wmax``, ``wild``, ``order``) for one element, with 0-based indices.

    The result has the fields of MATLAB ``vesselABC``. ``Ar``, ``Br``, ``Cr``
    and ``Dr`` are 6 x 6 lists; an element is ``None`` where MATLAB leaves the
    cell empty and 0 where there is no coupling. Nothing is saved to a file.

    MATLAB documentation
    --------------------
    From ``HYDRO/utils/vessel2ss.m``:

    vessel2ss computes the fluid memory transfer functions using SI.

       vesselABC = vessel2ss(vessel)

    Only potential coefficients A(w) and B(w) are used. Viscous damping is
    additive outside the radiation-memory model; use the constant matrix
    vessel.powerBased.Bv from computeManeuveringModel in the time-domain model.

    Load an MSS vessel structure from a WAMIT import or MSS-Capytaine export:

      load('myship')

    The WAMIT importer is located in HYDRO/vessels_wamit. For example,
    run from HYDRO/vessels_wamit/tanker_wamitData:

      vessel = wamit2vessel('tanker',10,246,46)

    Next, compute the fluid memory state-space models:

      vesselABC = vessel2ss(vessel)

    The computed data are stored in: *ABC.mat where * is equal to
    vessel.main.name. Identification requires the FDI toolbox and MATLAB
    signal/control functions. Legacy finite-frequency-only structures remain
    supported; the ShipX importer is no longer included.

    Inputs:
      vessel      MSS vessel structure

    Outputs the structure vesselABC with
      G           = spring stiffness
      MRB         = rigid-body mass matrix
      MA          = zero frequency added mass matrix
      Minv        = inv(MRB+MA)
      Ar,Br,cr,Dr = zero-speed state space models for fluid memory effect
      r_g         = [xg,yg,zg] vector from O to G

    Original author: Thor I. Fossen
    Date:       2004-08-25
    Revisions:  2008-02-15  Minor bug fixes
                2009-09-10  Frequency-domain implementation of fluid
                            memory effects using the Matlab FDI tools
    """
    freqs = np.asarray(vessel["freqs"], dtype=float).ravel()
    wamit = bool(freqs[-1] == 10)
    _check_frequencies(freqs, wamit)
    Nmax = freqs.size
    Nf = Nmax - 1 if wamit else Nmax  # WAMIT ends with infinite frequency
    w = freqs[:Nf]

    A = np.asarray(vessel["A"], dtype=float)
    B = np.asarray(vessel["B"], dtype=float)
    C = np.asarray(vessel["C"], dtype=float)
    speed0 = (0,) * (A.ndim - 3)  # the first speed
    MRB = np.asarray(vessel["MRB"], dtype=float)
    MA = A[(slice(None), slice(None), Nmax - 1, *speed0)].copy()
    G = C[(slice(None), slice(None), Nmax - 1, *(0,) * (C.ndim - 3))].copy()
    M = MRB + MA
    r_g = np.asarray(vessel["main"]["CG"], dtype=float).ravel()

    Ar, Br, Cr, Dr = ([[None] * 6 for _ in range(6)] for _ in range(4))
    for i, j in ELEMENTS_WAMIT if wamit else ELEMENTS_VERES:
        if np.sum(A[i, j]) == 0:
            Ar[i][j] = Br[i][j] = Cr[i][j] = Dr[i][j] = 0.0
            continue
        choice = {"wmin": wmin, "wmax": wmax, **(selections or {}).get((i, j), {})}
        data = (A[(i, j, slice(0, Nf), *speed0)], B[(i, j, slice(0, Nf), *speed0)])
        Ainf = A[(i, j, Nmax - 1, *speed0)] if wamit else 0.0
        Krad, Ainf_hat = FDIRadMod(
            w, data[0], Ainf, data[1], {"AinfFlag": int(wamit)}, **choice
        )
        if not wamit:
            MA[i, j] = Ainf_hat
        Ar[i][j], Br[i][j], Cr[i][j] = _tf2ss(*Krad)
        Dr[i][j] = 0.0

    matrices = (Ar, Br, Cr, Dr)
    if not wamit:
        for X in matrices:
            X[0][2] = X[0][4] = 0.0
    for X in matrices:
        for i, j in ((0, 2), (1, 3), (0, 4), (2, 4), (1, 5), (3, 5)):
            X[j][i] = X[i][j]

    return {
        "Ar": Ar,
        "Br": Br,
        "Cr": Cr,
        "Dr": Dr,
        "MRB": MRB,
        "MA": MA,
        "G": G,
        "Minv": np.linalg.inv(M),
        "r_g": r_g,
    }
