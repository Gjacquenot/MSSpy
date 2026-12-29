"""Motion sickness incidence ported from MSS ``LIBRARY/motionSickness``."""

import math

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .constants import mssConstants

Array = NDArray[np.float64]


def HMmsi(a_z: ArrayLike, w_e: ArrayLike) -> Array:
    """Motion sickness incidence (%) by O'Hanlon and McCauley (1974).

    MATLAB documentation
    --------------------
    From ``LIBRARY/motionSickness/HMmsi.m``:

    msi = HMmsi(a_z,w_e) computes the Motion Sickness Incidence using the
    method of O'Hanlon and McCauley (1974).

    Inputs:
      a_z: Vector of vertical accelerations (m/s^2) in NED
      w_e: Vector of encounter frequencies (rad/s)

    Outputs:
      msi: The percentage of persons that become seasick during a 2-hour voyage

    References:
      - A. R. J. M. Lloyd (1989). Seakeeping Behaviour in Rough Water.
      - E. V. Lewis (1989). Principles of Naval Architecture. Vol III.
      - J. F. O'Hanlon and M. E. McCauley (1974). Aerospace Medicine.

    References:
      - A. R. J. M. Lloyd (1989). Seakeeping Behaviour in Rough Water.
      - E. V. Lewis (1989). Principles of Naval Architecture. Vol III.
      - J. F. O'Hanlon and M. E. McCauley (1974). Aerospace Medicine.

    Original author: J. M. de la Cruz
    Date:      2000-03-28
    Revisions:
      2024-08-07 : Minor changes of notation/documentation.
      2025-02-25 : Replaced abs(a_z) with the rms value. Converted encounter
                   frequencies from rad/s to Hz
    """
    a_z = np.asarray(a_z, dtype=float).ravel()
    f_e = np.asarray(w_e, dtype=float).ravel() / (2 * np.pi)
    a_z_rms = np.sqrt(np.mean(a_z**2))
    mu_MSI = -0.819 + 2.32 * np.log10(np.maximum(f_e, 1e-6)) ** 2
    index = (-np.log10(a_z_rms / mssConstants().g) + mu_MSI) / (0.4 * np.sqrt(2))
    erf = np.vectorize(math.erf, otypes=[float])(index)
    return 100 * (0.5 * (1 - erf))


def ISOmsi(t: float) -> tuple[Array, Array]:
    """Return ``(a_z, w_e)``: the ISO 2631-3 RMS acceleration limits for ``t`` hours.

    MATLAB documentation
    --------------------
    From ``LIBRARY/motionSickness/ISOmsi.m``:

    ISO 2631-3, 1997 Motion Sickness Index (MSI)
    [a_z, w_e] = ISOmsi(t) computes a_z and w_e as a function of time t.

    INPUTS:
      t   : Time in hours

    OUTPUTS:
      a_z : Mean of absolute vertical acceleration (m/s²)
      w_e : Wave encounter frequency (rad/s)

    a_z plotted against w_e represents an MSI of 10%, meaning 10% of people
    will experience motion sickness after `t` hours of exposure.

    Refs.
      - A. R. J. M. Lloyd (1989). Seakeeping Behaviour in Rough Water. Ellis
        Horwood Ltd.
      - E. V. Lewis (Ed.) (1989). Principles of Naval Architecture. Vol III
        Motions in Waves and Controllability, 2nd. ed., SNAME.
      - J.F. O'Hanlon and M. E. McCauley (1974). Motion Sickness Incidence as
        a Function of Vertical Sinusoidal Motion. Aerospace Medicine
        AM-45(4):366-369.

    Original author: Thor I. Fossen
    Date:      2001-11-5
    Revisions: Optimized for vectorized computation
    """
    f = 0.1 + 0.03 * np.arange(18)  # Hz
    t = max(t, np.finfo(float).eps)
    a_z = np.full(f.shape, 0.5 * np.sqrt(2 / t))
    high = f >= 0.315
    a_z[high] *= 6.8837 * f[high] ** 1.67
    return a_z, 2 * np.pi * f
