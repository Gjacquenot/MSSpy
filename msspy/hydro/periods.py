"""Time constants and natural periods for DP, MSS ``HYDRO/DPperiods.m``."""

from collections.abc import Mapping

import numpy as np
from numpy.typing import NDArray

from ..library.periods import vesselPeriods

Array = NDArray[np.float64]


def DPperiods(vessel: Mapping) -> tuple[Array, Array]:
    """Return ``(T, zeta)`` for the six degrees of freedom.

    ``T`` holds time constants in surge, sway and yaw and damped periods in
    heave, roll and pitch; ``zeta`` is -1 where there is no oscillation.
    Viscous damping is included when the vessel has ``powerBased["Bv"]``.

    MATLAB documentation
    --------------------
    From ``HYDRO/DPperiods.m``:

    DPperiods computes the DP periods and relative damping factors

     [T,zeta] = DPperiods(vessel,display)

     Inputs:
        vessel    : MSS vessel structure
        display   : 0 no display, 1 display results

     Outputs:
        T(1:6)    : Time constants in surge, sway, and yaw
                  : natural periods in heave, roll, and pitch
        zeta(1:6) : relative damping factors in heave, roll, and pitch
                  : -1 for surge, sway and yaw

    Original author: Thor I. Fossen
    Date:      2005-09-26
    Revisions:
      2026-03-30 : New formulas for periods/time constants based on vesselPeriods.m
      2026-10-28 : Read viscous damping from vessel.powerBased.Bv.
    """
    freqs = np.asarray(vessel["freqs"], dtype=float).ravel()
    MRB = np.asarray(vessel["MRB"], dtype=float)
    A = np.asarray(vessel["A"], dtype=float)
    B = np.asarray(vessel["B"], dtype=float)
    C = np.asarray(vessel["C"], dtype=float)
    if A.ndim == 4:
        A, B = A[..., 0], B[..., 0]
    if C.ndim == 4:
        C = C[..., 0]
    G = C[:, :, freqs.size - 1]
    powerBased = vessel.get("powerBased", {})
    viscous = "Bv" in powerBased
    if viscous:
        Bv = np.asarray(powerBased["Bv"], dtype=float)
        B = B + (Bv if Bv.ndim == 2 else Bv[:, :, 0])[:, :, None]

    T = np.zeros(6)
    zeta = np.full(6, -1.0)
    for i in (0, 1, 5):
        # without viscous damping, 20% of the largest damping is used
        damping = B[i, i, 0] if viscous else 0.2 * B[i, i].max()
        T[i] = (MRB[i, i] + A[i, i, 0]) / damping
    T[2:5], zeta[2:5], _, _ = vesselPeriods(freqs, MRB, A, B, G, "coupled")
    return T, zeta
