"""Small utilities ported from MSS ``GNC``."""

import numpy as np
from numpy.typing import ArrayLike, NDArray

Array = NDArray[np.float64]


def rangeCheck(x: ArrayLike, lower: float, upper: float) -> None:
    """Raise ``ValueError`` if any element of ``x`` is outside [lower, upper]."""
    x = np.asarray(x, dtype=float)
    if np.any(x < lower) or np.any(x > upper):
        raise ValueError(f"Value must be in the range [{lower}, {upper}]")


def sat(x: ArrayLike, x_max: ArrayLike) -> Array:
    """Saturate ``x`` to [-x_max, x_max]."""
    x_max = np.asarray(x_max, dtype=float)
    if np.any(x_max <= 0):
        raise ValueError("x_max must contain positive elements")
    return np.clip(np.asarray(x, dtype=float), -x_max, x_max)


def satlim(x: ArrayLike, x_min: ArrayLike, x_max: ArrayLike) -> Array:
    """Saturate ``x`` to [x_min, x_max]."""
    x_min = np.asarray(x_min, dtype=float)
    x_max = np.asarray(x_max, dtype=float)
    if np.any(x_min >= x_max):
        raise ValueError("Each element of x_min must be smaller than that of x_max")
    return np.clip(np.asarray(x, dtype=float), x_min, x_max)
