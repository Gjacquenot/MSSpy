"""Nomoto ship steering models, MSS ``GNC/nomoto.m``."""

from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]


class NomotoResponse(NamedTuple):
    w: Array  # rad/s
    mag1: Array  # 1st-order model
    mag2: Array  # 2nd-order model
    phase1: Array  # rad
    phase2: Array


def nomoto(T1: float, T2: float, T3: float, K: float) -> NomotoResponse:
    """Bode data of the 1st- and 2nd-order Nomoto models, which MATLAB plots.

    H1 = K / (s (1 + T s)) with T = T1 + T2 - T3, and
    H2 = K (1 + T3 s) / (s (1 + T1 s)(1 + T2 s)). The magnitudes are not in dB.

    MATLAB documentation
    --------------------
    From ``GNC/nomoto.m``:

    NOMOTO(T1,T2,T3,K) generates the Bode plots for

                 K                       K (1+T3s)
     H1(s) = ---------       H2(s) = -------------------
              (1+Ts)s                  s(1+T1s)(1+T2s)

    Original author: Thor I. Fossen
    Date:     19th June 2001
    Revisions:
      2026-11-01 - Direct frequency response for base MATLAB and GNU Octave.
    """
    T = T1 + T2 - T3
    w = np.logspace(-4, 1, 500)
    s = 1j * w
    H1 = K / (s * (1 + T * s))
    H2 = K * (1 + T3 * s) / (s * (1 + T1 * s) * (1 + T2 * s))
    shift = 2 * np.pi if K < 0 else 0.0  # for a course unstable ship
    phase1, phase2 = (np.unwrap(np.angle(H)) - shift for H in (H1, H2))
    return NomotoResponse(w, np.abs(H1), np.abs(H2), phase1, phase2)
