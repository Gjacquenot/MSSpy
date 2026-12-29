"""Shared helpers of the simulation scripts."""

from collections.abc import Callable
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray


class UniformSource(Protocol):
    """Where the random phases come from, such as ``np.random.Generator``.

    The methods are properties here, so that type checkers accept the
    overloaded methods of NumPy.
    """

    @property
    def random(self) -> Callable[..., Any]:
        """``random(size)``: uniform numbers in [0, 1)."""


class RandomSource(UniformSource, Protocol):
    """Where a simulation also draws its noise from."""

    @property
    def standard_normal(self) -> Callable[..., Any]:
        """``standard_normal(size)``: normal numbers, mean 0 and variance 1."""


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
