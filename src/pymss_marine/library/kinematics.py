"""Kinematics functions ported from MSS ``LIBRARY/kinematics``.

Function names match the upstream MATLAB names so they are easy to trace.
"""

import numpy as np
from numpy.typing import ArrayLike, NDArray


def Smtrx(a: ArrayLike) -> NDArray[np.float64]:
    """Return the 3x3 skew-symmetric matrix S(a), so that S(a) @ b == a x b."""
    a1, a2, a3 = np.asarray(a, dtype=float).reshape(3)
    return np.array(
        [
            [0.0, -a3, a2],
            [a3, 0.0, -a1],
            [-a2, a1, 0.0],
        ]
    )


def ssa(angle: ArrayLike, unit: str = "rad") -> NDArray[np.float64]:
    """Map an angle to [-pi, pi), or to [-180, 180) when ``unit`` is "deg"."""
    if unit == "rad":
        half_turn = np.pi
    elif unit == "deg":
        half_turn = 180.0
    else:
        raise ValueError(f"Invalid unit {unit!r}: must be 'deg' or 'rad'")
    return np.mod(np.asarray(angle, dtype=float) + half_turn, 2 * half_turn) - half_turn
