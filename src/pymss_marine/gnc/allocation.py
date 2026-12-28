"""Control allocation ported from MSS ``GNC``."""

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..library.numerical_methods import invQR

Array = NDArray[np.float64]


def allocPseudoinverse(
    K: ArrayLike, T: ArrayLike, W: ArrayLike, tau: ArrayLike
) -> Array:
    """Unconstrained weighted pseudo-inverse allocation of ``tau``."""
    K, T, W = (np.asarray(m, dtype=float) for m in (K, T, W))
    tau = np.asarray(tau, dtype=float).ravel()
    for name, m in (("W", W), ("K", K)):
        if np.linalg.det(m) == 0 or not np.array_equal(m, np.diag(np.diag(m))):
            raise ValueError(f"{name} must be a positive diagonal matrix")
    Winv = np.diag(1 / np.diag(W))
    Kinv = np.diag(1 / np.diag(K))
    return Kinv @ Winv @ T.T @ invQR(T @ Winv @ T.T) @ tau
