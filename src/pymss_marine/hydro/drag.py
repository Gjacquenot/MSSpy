"""Cross-flow drag coefficients ported from MSS ``HYDRO``."""

import numpy as np
from numpy.typing import ArrayLike

# B/(2T), CY_2D (Hoerner 1965)
_HOERNER = np.array(
    [
        [0.0108623, 1.96608],
        [0.176606, 1.96573],
        [0.353025, 1.89756],
        [0.451863, 1.78718],
        [0.472838, 1.58374],
        [0.492877, 1.27862],
        [0.493252, 1.21082],
        [0.558473, 1.08356],
        [0.646401, 0.998631],
        [0.833589, 0.87959],
        [0.988002, 0.828415],
        [1.30807, 0.759941],
        [1.63918, 0.691442],
        [1.85998, 0.657076],
        [2.31288, 0.630693],
        [2.59998, 0.596186],
        [3.00877, 0.586846],
        [3.45075, 0.585909],
        [3.7379, 0.559877],
        [4.00309, 0.559315],
    ]
)

# Reynolds number, Cd of a circular cylinder
_CYLINDER = np.array(
    [
        [10211.0405297256, 1.20769],
        [15543.5423211490, 1.20369],
        [24434.8681540938, 1.20823],
        [35719.8807222993, 1.21060],
        [60880.7508493947, 1.21093],
        [86174.7436190610, 1.20901],
        [118086.431856986, 1.21134],
        [149262.255516420, 1.21148],
        [214708.876786124, 1.21171],
        [230940.445891927, 1.20109],
        [271581.385758833, 1.16918],
        [297098.185911873, 1.11163],
        [325252.018159382, 1.00926],
        [361942.848517458, 0.89411],
        [409798.156149477, 0.70855],
        [475302.392082697, 0.53155],
        [524734.960427919, 0.40785],
        [578921.928291835, 0.32683],
        [638292.879987135, 0.28422],
        [744046.366191920, 0.29711],
        [853237.628592033, 0.32280],
        [1068685.70450627, 0.38909],
        [1393381.37138896, 0.47033],
        [1831850.38455424, 0.53878],
        [2258395.50114555, 0.58372],
        [2899011.91287642, 0.62868],
        [3663279.03082383, 0.64803],
        [4937305.49552761, 0.67808],
    ]
)

# L/B, finite-length correction
_ASPECT = [2, 5, 10, 20, 40, 50, 100]
_KAPPA_SUBCRITICAL = [0.58, 0.62, 0.68, 0.74, 0.82, 0.87, 0.98]
_KAPPA_SUPERCRITICAL = [0.80, 0.80, 0.82, 0.90, 0.98, 0.99, 1.00]


def Hoerner(B: float, T: float) -> float:
    """2-D cross-flow drag coefficient from beam ``B`` and draft ``T``."""
    for name, value in (("B", B), ("T", T)):
        if not (np.isfinite(value) and value > 0):
            raise ValueError(f"{name} must be a positive, finite scalar")
    # np.interp holds the end values outside the table, as upstream does.
    return float(np.interp(B / (2 * T), _HOERNER[:, 0], _HOERNER[:, 1]))


def cylinderDrag(L: float, B: float, nu_r: ArrayLike) -> float:
    """2-D cross-flow drag coefficient of a cylinder of length ``L``, diameter ``B``."""
    nu_r = np.asarray(nu_r, dtype=float)
    Re = np.hypot(nu_r[1], nu_r[2]) * B / 1e-6
    Cd = np.interp(Re, _CYLINDER[:, 0], _CYLINDER[:, 1])
    table = _KAPPA_SUBCRITICAL if Re < 2e5 else _KAPPA_SUPERCRITICAL
    return float(Cd * np.interp(L / B, _ASPECT, table))
