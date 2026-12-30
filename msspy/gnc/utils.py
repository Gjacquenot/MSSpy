"""Small utilities ported from MSS ``GNC``.

MATLAB documentation
--------------------
From ``GNC/utils/conversion.m``:

CONVERSION defines global conversion factors for GNC applications.

D2R      = pi/180;  (rad to deg)
R2D      = 180/pi;  (deg to rad)
MS2KNOTS = 1.94270; (m/s to knots)
KNOTS2MS = 0.51475; (knots to m/s)

Original author: Thor I. Fossen
Date:      18 July 2016
Revisions:
"""

from collections.abc import Mapping

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .._matlab import mat2str, number

Array = NDArray[np.float64]

# Unit conversions, MSS ``GNC/utils/conversion.m``
D2R = np.pi / 180  # deg to rad
R2D = 180 / np.pi  # rad to deg
MS2KNOTS = 1.94270  # m/s to knots
KNOTS2MS = 0.51475  # knots to m/s


def rangeCheck(x: ArrayLike, lower: float, upper: float) -> None:
    """Raise ``ValueError`` if any element of ``x`` is outside [lower, upper].

    MATLAB documentation
    --------------------
    From ``GNC/utils/rangeCheck.m``:

    Validates that a value or values are within a specified range.
    rangeCheck(x, lower, upper) throws an error if any element of x
    is not within the range defined by lower and upper inclusive. This
    function is used to enforce that variables meet expected range conditions.

    Inputs:
      x:     Numeric scalar or array to be checked.
      lower: Numeric scalar specifying the minimum allowable value of x.
      upper: Numeric scalar specifying the maximum allowable value of x.

     Outputs:
      None

     Example:
      rangeCheck(500, 0, 1525) % No error expected
      rangeCheck([-10, 100, 200], 0, 150) % Error expected

    See also: mustBeInRange

    Original author: Thor I. Fossen
    Date:       2024-04-19
    """
    x = np.asarray(x, dtype=float)
    if np.any(x < lower) or np.any(x > upper):
        raise ValueError(f"Value must be in the range [{lower}, {upper}]")


def sat(x: ArrayLike, x_max: ArrayLike) -> Array:
    """Saturate ``x`` to [-x_max, x_max].

    MATLAB documentation
    --------------------
    From ``GNC/sat.m``:

    x = sat(x, x_max) saturates the input x at the specified maximum absolute
    value x_max. If the inputs are vectors, saturation is performed elementwise.

    Symmetric saturation:
      -x_max <= x <= x_max

    For asymmetric saturation limits, use:
      x = satlim(x, x_min, x_max)

    Examples:
      tau = sat(tau, tau_max);          % -tau_max <= tau <= tau_max
      n   = satlim(n, n_min, n_max);    % n_min <= n <= n_max

    Inputs:
      x:     Scalar or vector of numerical values.
      x_max: Maximum allowable absolute value.

    Outputs:
      x:     Saturated values.

    Original author: Thor I. Fossen
    Date: 2024-04-20
    Revisions:
      2024-06-05 : Extended to accept vectors as inputs.
      2026-06-27 : Added reference to satlim() for asymmetric saturation.
    """
    x_max = np.asarray(x_max, dtype=float)
    if np.any(x_max <= 0):
        raise ValueError("x_max must contain positive elements")
    return np.clip(np.asarray(x, dtype=float), -x_max, x_max)


def satlim(x: ArrayLike, x_min: ArrayLike, x_max: ArrayLike) -> Array:
    """Saturate ``x`` to [x_min, x_max].

    MATLAB documentation
    --------------------
    From ``GNC/satlim.m``:

    x = satlim(x, x_min, x_max) saturates the input x between the specified lower
    and upper limits. If the inputs are vectors, saturation is performed elementwise.

    Asymmetric saturation:
      x_min <= x <= x_max

    For symmetric saturation about zero, use:
      x = sat(x, x_max)

    Examples:
      n   = satlim(n, n_min, n_max);
      u   = satlim(u, 0, 1);
      tau = sat(tau, tau_max);

    Inputs:
      x:     Scalar or vector of numerical values.
      x_min: Lower saturation limit.
      x_max: Upper saturation limit.

    Outputs:
      x:     Saturated values.

    Original author: Thor I. Fossen
    Date: 2026-06-27
    """
    x_min = np.asarray(x_min, dtype=float)
    x_max = np.asarray(x_max, dtype=float)
    if np.any(x_min >= x_max):
        raise ValueError("Each element of x_min must be smaller than that of x_max")
    return np.clip(np.asarray(x, dtype=float), x_min, x_max)


def displayVesselStructure(vessel: Mapping, display: bool = True) -> str:
    """Print every field of a vessel structure, and return the text.

    Scalars, strings and vectors take one line. A matrix is written on the
    lines that follow its name, with 5 significant digits; MATLAB lays it out
    its own way. Other values are shown as ``[Complex Value]``. With
    ``display=False`` nothing is printed.

    MATLAB documentation
    --------------------
    From ``GNC/utils/displayVesselStructure.m``:

    displayVesselStructure prints all parameters in the vessel structure
    """
    lines = [
        "Vessel Parameters:",
        f"{'Field':<20} {'Value':<10}",
        f"{'-' * 20} {'-' * 10}",
    ]
    for name, value in vessel.items():
        if isinstance(value, str):
            lines.append(f"{name:<20} {value:<10}")
            continue
        try:
            array = np.asarray(value)
        except ValueError:  # a list of arrays of different shapes, a cell array
            array = np.empty((), dtype=object)
        if array.dtype.kind not in "iuf":
            lines.append(f"{name:<20} {'[Complex Value]':<10}")
        elif array.size == 1 and array.ndim <= 2:
            lines.append(f"{name:<20} {number(array.item()):<10}")
        elif array.size == 0:
            lines.append(f"{name:<20}")
        elif array.ndim == 1 or (array.ndim == 2 and 1 in array.shape):
            lines.append(f"{name:<20} {mat2str(array):<10}")
        elif array.ndim == 2:
            cells = [[number(float(x), 5) for x in row] for row in array]
            width = max(len(cell) for row in cells for cell in row)
            lines.append(f"{name:<20}")
            lines += ["".join(f"   {cell:>{width}}" for cell in row) for row in cells]
        else:
            lines.append(f"{name:<20} {'[Complex Value]':<10}")
    text = "\n".join(lines) + "\n"
    if display:
        print(text, end="")
    return text
