"""Motion sickness incidence ported from MSS ``LIBRARY/motionSickness``."""

import math

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .constants import mssConstants

Array = NDArray[np.float64]


def HMmsi(a_z: ArrayLike, w_e: ArrayLike) -> Array:
    """Motion sickness incidence (%) by O'Hanlon and McCauley (1974)."""
    a_z = np.asarray(a_z, dtype=float).ravel()
    f_e = np.asarray(w_e, dtype=float).ravel() / (2 * np.pi)
    a_z_rms = np.sqrt(np.mean(a_z**2))
    mu_MSI = -0.819 + 2.32 * np.log10(np.maximum(f_e, 1e-6)) ** 2
    index = (-np.log10(a_z_rms / mssConstants().g) + mu_MSI) / (0.4 * np.sqrt(2))
    erf = np.vectorize(math.erf, otypes=[float])(index)
    return 100 * (0.5 * (1 - erf))


def ISOmsi(t: float) -> tuple[Array, Array]:
    """Return ``(a_z, w_e)``: the ISO 2631-3 RMS acceleration limits for ``t`` hours."""
    f = 0.1 + 0.03 * np.arange(18)  # Hz
    t = max(t, np.finfo(float).eps)
    a_z = np.full(f.shape, 0.5 * np.sqrt(2 / t))
    high = f >= 0.315
    a_z[high] *= 6.8837 * f[high] ** 1.67
    return a_z, 2 * np.pi * f
