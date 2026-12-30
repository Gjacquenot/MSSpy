"""Number formats of MATLAB, for the functions that print."""

import numpy as np
from numpy.typing import ArrayLike


def number(value: float, precision: int = 6) -> str:
    """``value`` as MATLAB's ``%.<precision>g`` writes it."""
    text = f"{value + 0.0:.{precision}g}"  # + 0.0 turns -0 into 0
    return text.replace("inf", "Inf").replace("nan", "NaN")


def mat2str(value: ArrayLike, precision: int = 15) -> str:
    """MATLAB's ``mat2str`` of a real scalar, vector or matrix."""
    array = np.asarray(value)
    if array.ndim < 2:
        array = array.reshape(1, -1)
    if array.size == 0:
        return f"zeros({array.shape[0]},{array.shape[1]})"
    rows = ";".join(" ".join(number(float(x), precision) for x in row) for row in array)
    return rows if array.size == 1 else f"[{rows}]"
