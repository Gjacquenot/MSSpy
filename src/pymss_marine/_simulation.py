"""Shared helpers of the simulation scripts."""

import numpy as np
from numpy.typing import NDArray


def time_vector(T_final: float, h: float) -> NDArray[np.float64]:
    """Return the sample times ``0:h:T_final`` of MATLAB."""
    if np.ndim(T_final) != 0 or not (np.isfinite(T_final) and T_final >= 0):
        raise ValueError("T_final must be a finite nonnegative number")
    N = int(np.floor(T_final / h * (1 + 4 * np.finfo(float).eps))) + 1
    return h * np.arange(N)


def records(t: NDArray[np.float64], **widths: int) -> dict:
    """Return ``{"time": t}`` with one zero array of ``len(t)`` rows per field."""
    data = {"time": t}
    for name, width in widths.items():
        data[name] = np.zeros((t.size, width) if width > 1 else t.size)
    return data
