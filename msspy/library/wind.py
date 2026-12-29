"""Wind loads and wind-sea relations ported from MSS ``LIBRARY/environment``."""

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .constants import mssConstants

Array = NDArray[np.float64]

_RHO_AIR = 1.224  # value used by the upstream wind load functions

# Coefficient tables of Isherwood (1972); the first column is the angle (deg)
_CX = np.array(
    [
        [0.0, 2.152, -5.0, 0.243, -0.164, 0.0, 0.0, 0.0],
        [10.0, 1.714, -3.33, 0.145, -0.121, 0.0, 0.0, 0.0],
        [20.0, 1.818, -3.97, 0.211, -0.143, 0.0, 0.0, 0.033],
        [30.0, 1.965, -4.81, 0.243, -0.154, 0.0, 0.0, 0.041],
        [40.0, 2.333, -5.99, 0.247, -0.19, 0.0, 0.0, 0.042],
        [50.0, 1.726, -6.54, 0.189, -0.173, 0.348, 0.0, 0.048],
        [60.0, 0.913, -4.68, 0.0, -0.104, 0.482, 0.0, 0.052],
        [70.0, 0.457, -2.88, 0.0, -0.068, 0.346, 0.0, 0.043],
        [80.0, 0.341, -0.91, 0.0, -0.031, 0.0, 0.0, 0.032],
        [90.0, 0.355, 0.0, 0.0, 0.0, -0.247, 0.0, 0.018],
        [100.0, 0.601, 0.0, 0.0, 0.0, -0.372, 0.0, -0.02],
        [110.0, 0.651, 1.29, 0.0, 0.0, -0.582, 0.0, -0.031],
        [120.0, 0.564, 2.54, 0.0, 0.0, -0.748, 0.0, -0.024],
        [130.0, -0.142, 3.58, 0.0, 0.047, -0.7, 0.0, -0.028],
        [140.0, -0.677, 3.64, 0.0, 0.069, -0.529, 0.0, -0.032],
        [150.0, -0.723, 3.14, 0.0, 0.064, -0.475, 0.0, -0.032],
        [160.0, -2.148, 2.56, 0.0, 0.081, 0.0, 1.27, -0.027],
        [170.0, -2.707, 3.97, -0.175, 0.126, 0.0, 1.81, 0.0],
        [180.0, -2.529, 3.76, -0.174, 0.128, 0.0, 1.55, 0.0],
    ]
)
_CY = np.array(
    [
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [10.0, 0.096, 0.22, 0.0, 0.0, 0.0, 0.0, 0.0],
        [20.0, 0.176, 0.71, 0.0, 0.0, 0.0, 0.0, 0.0],
        [30.0, 0.225, 1.38, 0.0, 0.023, 0.0, -0.29, 0.0],
        [40.0, 0.329, 1.82, 0.0, 0.043, 0.0, -0.59, 0.0],
        [50.0, 1.164, 1.26, 0.121, 0.0, -0.242, -0.95, 0.0],
        [60.0, 1.163, 0.96, 0.101, 0.0, -0.177, -0.88, 0.0],
        [70.0, 0.916, 0.53, 0.069, 0.0, 0.0, -0.65, 0.0],
        [80.0, 0.844, 0.55, 0.082, 0.0, 0.0, -0.54, 0.0],
        [90.0, 0.889, 0.0, 0.138, 0.0, 0.0, -0.66, 0.0],
        [100.0, 0.799, 0.0, 0.155, 0.0, 0.0, -0.55, 0.0],
        [110.0, 0.797, 0.0, 0.151, 0.0, 0.0, -0.55, 0.0],
        [120.0, 0.996, 0.0, 0.184, 0.0, -0.212, -0.66, 0.34],
        [130.0, 1.014, 0.0, 0.191, 0.0, -0.28, -0.69, 0.44],
        [140.0, 0.784, 0.0, 0.166, 0.0, -0.209, -0.53, 0.38],
        [150.0, 0.536, 0.0, 0.176, -0.029, -0.163, 0.0, 0.27],
        [160.0, 0.251, 0.0, 0.106, -0.022, 0.0, 0.0, 0.0],
        [170.0, 0.125, 0.0, 0.046, -0.012, 0.0, 0.0, 0.0],
        [180.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    ]
)
_CN = np.array(
    [
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [10.0, 0.0596, 0.061, 0.0, 0.0, 0.0, -0.074],
        [20.0, 0.1106, 0.204, 0.0, 0.0, 0.0, -0.17],
        [30.0, 0.2258, 0.245, 0.0, 0.0, 0.0, -0.38],
        [40.0, 0.2017, 0.457, 0.0, 0.0067, 0.0, -0.472],
        [50.0, 0.1759, 0.573, 0.0, 0.0118, 0.0, -0.523],
        [60.0, 0.1925, 0.48, 0.0, 0.0115, 0.0, -0.546],
        [70.0, 0.2133, 0.315, 0.0, 0.0081, 0.0, -0.526],
        [80.0, 0.1827, 0.254, 0.0, 0.0053, 0.0, -0.443],
        [90.0, 0.2627, 0.0, 0.0, 0.0, 0.0, -0.508],
        [100.0, 0.2102, 0.0, -0.0195, 0.0, 0.0335, -0.492],
        [110.0, 0.1567, 0.0, -0.0258, 0.0, 0.0497, -0.457],
        [120.0, 0.0801, 0.0, -0.0311, 0.0, 0.074, -0.396],
        [130.0, -0.0189, 0.0, -0.0488, 0.0101, 0.1128, -0.42],
        [140.0, 0.0256, 0.0, -0.0422, 0.01, 0.0889, -0.463],
        [150.0, 0.0552, 0.0, -0.0381, 0.0109, 0.0689, -0.476],
        [160.0, 0.0881, 0.0, -0.0306, 0.0091, 0.0366, -0.415],
        [170.0, 0.0851, 0.0, -0.0122, 0.0025, 0.0, -0.22],
        [180.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    ]
)


def hs2vw(Hs: ArrayLike) -> Array:
    """Wind speed (m/s) corresponding to the significant wave height ``Hs`` (m).

    MATLAB documentation
    --------------------
    From ``LIBRARY/environment/hs2vw.m``:

    This function converts the significant wave height Hs into an equivalent wind
    speed Vw according to

           Vwc= sqrt((Hs*g/0.21));

    Use:  [Vw]=hs2vw(Hs)
    Hs -Significant wave height [m].
    Vw -Wind speed [m/s]
    """
    return np.sqrt(np.asarray(Hs, dtype=float) * mssConstants().g / 0.21)


def vw2hs(Vw: ArrayLike) -> Array:
    """Significant wave height (m) of a fully developed sea at wind speed ``Vw``.

    MATLAB documentation
    --------------------
    From ``LIBRARY/environment/vw2hs.m``:

    This function converts the average wind speed Vw to significant wave
    height Hs according to: Hs =  0.21 Vw^2 / g

    Inputs:
      Vw : Wind speed (m/s)

    Outputs:
      Hs : Significant wave height (m)

    References:
      Fossen, T. I. (2027). Handbook of Marine Craft Hydrodynamics and Motion
      Control, 3rd ed., John Wiley & Sons Ltd., Chichester, UK.

    Original author: Tristan Perez
    Date:       2005-03-12
    Revisions:
    """
    return 0.21 * np.asarray(Vw, dtype=float) ** 2 / mssConstants().g


def isherwood72(
    gamma_r: ArrayLike,
    V_r: float,
    Loa: float,
    B: float,
    ALw: float,
    AFw: float,
    A_SS: float,
    S: float,
    C: float,
    M: float,
) -> tuple[Array, Array, Array, Array]:
    """Wind forces on merchant ships. Return ``(tau_w, CX, CY, CN)``.

    ``tau_w`` is [X, Y, N], with one column per angle if ``gamma_r`` is an array.

    MATLAB documentation
    --------------------
    From ``LIBRARY/environment/isherwood72.m``:

    [tau_w,CX,CY,CN] = isherwood72(gamma_r,V_r,Loa,B,ALw,AFw,A_SS,S,C,M)
    returns the wind force/moment vector tau_w = [tauX, tauY, tauN]
    and the optionally wind coefficients CX, CY, and CN for merchant ships
    using the formulas of Isherwood (1972). Each column of tau_w holds
    the loads for one angle. The optional coefficients use the lookup angle
    in [0, 180] degrees. The wind-side sign is applied to the loads.

    INPUTS:
    gamma_r : Relative wind angle (rad), scalar or vector, positive to port
    V_r     : Relative wind speed (m/s)
    Loa     : Length overall (m)
    B         : Beam (m)
    ALw     : Lateral projected area (m^2)
    AFw     : Frontal projected area (m^2)
    A_SS    : Lateral projected area of superstructure (m^2)
    S         : Length of perimeter of lateral projection of model (m) excluding
                waterline and slender bodies such as masts and ventilators (m)
    C         : Distance from bow of centroid of lateral projected area (m)
    M         : Number of distinct groups of masts or king posts seen in lateral
                projection; king posts close against the bridge front are not
              included

    References:

      R. M. Isherwood (1972). Wind Resistance of Merchant Ships.
       RINA Transcripts 115, 327-338.

    See also: blendermann94.m and exWindForce.m.

    Original author: Thor I. Fossen
    Date:      2001-09-10
    Revisions: 2004-04.19 - Bugfix. Changed velocity from knots to m/s.
               2008-11-20 - Changed name from windcoef to isherwood72, updated
                            signs and notation to comply with Blendermann (1994).
               2024-07-01 - Ensured that gamma_r is between 0-180 degrees when
                            interpolating data.
    """
    gamma_r = np.asarray(gamma_r, dtype=float)
    angle = np.mod(np.abs(np.rad2deg(gamma_r)), 360)
    wind_side = np.sign(gamma_r) * np.sign(180 - angle)
    angle = np.minimum(angle, 360 - angle)

    def coefficients(table: Array) -> list[Array]:
        return [np.interp(angle, table[:, 0], column) for column in table[:, 1:].T]

    A0, A1, A2, A3, A4, A5, A6 = coefficients(_CX)
    B0, B1, B2, B3, B4, B5, B6 = coefficients(_CY)
    C0, C1, C2, C3, C4, C5 = coefficients(_CN)
    side = 2 * ALw / Loa**2
    front = 2 * AFw / B**2
    CX = -(
        A0
        + A1 * side
        + A2 * front
        + A3 * (Loa / B)
        + A4 * (S / Loa)
        + A5 * (C / Loa)
        + A6 * M
    )
    CY = (
        B0
        + B1 * side
        + B2 * front
        + B3 * (Loa / B)
        + B4 * (S / Loa)
        + B5 * (C / Loa)
        + B6 * A_SS / ALw
    )
    CN = C0 + C1 * side + C2 * front + C3 * (Loa / B) + C4 * (S / Loa) + C5 * (C / Loa)
    q = 0.5 * _RHO_AIR * V_r**2
    tau_w = np.array(
        [
            q * CX * AFw,
            q * CY * ALw * wind_side,
            q * CN * ALw * Loa * wind_side,
        ]
    )
    return tau_w, CX, CY, CN


# CDt, CDl_AF(bow), CDl_AF(stern), delta, kappa for the 17 vessel types
_BLENDERMANN = np.array(
    [
        [0.95, 0.55, 0.60, 0.80, 1.2],
        [0.85, 0.65, 0.55, 0.40, 1.7],
        [0.85, 0.55, 0.50, 0.40, 1.4],
        [0.90, 0.55, 0.55, 0.40, 1.4],
        [0.85, 0.60, 0.65, 0.65, 1.1],
        [0.90, 0.60, 0.80, 0.55, 1.7],
        [1.00, 0.5 * (0.70 + 1.00), 0.5 * (0.75 + 1.10), 0.10, 1.7],
        [0.90, 0.45, 0.50, 0.80, 1.1],
        [0.95, 0.70, 0.70, 0.40, 1.1],
        [0.70, 0.60, 0.65, 0.50, 1.1],
        [0.90, 0.55, 0.80, 0.55, 1.2],
        [0.90, 0.40, 0.40, 0.80, 1.2],
        [0.85, 0.55, 0.65, 0.60, 1.4],
        [0.90, 0.55, 0.60, 0.60, 1.1],
        [0.70, 0.90, 0.55, 0.40, 3.1],
        [0.70, 0.75, 0.55, 0.40, 2.2],
        [0.85, 0.55, 0.55, 0.65, 1.1],
    ]
)


def blendermann94(
    gamma_r: ArrayLike,
    V_r: float,
    AFw: float,
    ALw: float,
    sH: float,
    sL: float,
    Loa: float,
    vessel_no: int,
) -> tuple[Array, Array, Array, Array, Array]:
    """Wind forces by Blendermann (1994). Return ``(tau_w, CX, CY, CK, CN)``.

    ``vessel_no`` is the upstream vessel type number, 1 to 17.

    An array ``gamma_r`` is treated element by element, as upstream does for a
    column vector (a MATLAB row vector gives a matrix there).

    MATLAB documentation
    --------------------
    From ``LIBRARY/environment/blendermann94.m``:

    The function [tau_w,CX,CY,CK,CN] = blendermann94(gamma_r,V_r,AFw,ALw,sH,
    sL,Loa,vessel_no) returns the wind force/moment vector
    tau_w = [tausX, tauY, tauN] and the optionally wind coefficients CX, CY,
    CK, and CN for merchant ships using the formulas of Blendermann (1994).

    INPUTS:
    gamma_r   : Relative wind angle (rad)
    V_r       : Relative wind speed (m/s)
    ALw       : Lateral projected area (m^2)
    AFw       : Frontal projected area (m^2)
    sH        : Vertical distance to centroid of ALw (from water line)
    sL        : Horizontal distance to centroid of ALw (from main section)
    Loa       : Length overall (m)
    vessel_no :
      1.  Car carrier
      2.  Cargo vessel, loaded
      3.  Cargo vessel, container on deck
      4.  Container ship, loaded
      5.  Destroyer
      6.  Diving support vessel
      7.  Drilling vessel
      8.  Ferry
      9.  Fishing vessel
      10. Liquefied natural gas tanker
      11. Offshore supply vessel
      12. Passenger liner
      13. Research vessel
      14. Speed boat
      15. Tanker, loaded
      16. Tanker, in ballast
      17. Tender

    References:

      W. Blendermann (1994). Parameter Identification of Wind Loads on Ships.
        Journal of Wind Engineering and Industrial Aerodynamics 51, pp. 339-351.
      Fossen, T. I. (2027). Handbook of Marine Craft Hydrodynamics and Motion
      Control, 3rd ed., John Wiley & Sons Ltd., Chichester, UK.

    See also: isherwood72.m.

    Original author: Thor I. Fossen
    Date:      2008-11-20
    Revisions:
    """
    if vessel_no not in range(1, len(_BLENDERMANN) + 1):
        raise ValueError("vessel_no must be between 1 and 17")
    gamma_r = np.asarray(gamma_r, dtype=float)
    CDt, bow, stern, delta, kappa = _BLENDERMANN[vessel_no - 1]
    CDlAF = np.where(np.abs(gamma_r) <= np.pi / 2, bow, stern)
    CDl = CDlAF * AFw / ALw
    den = 1 - 0.5 * delta * (1 - CDl / CDt) * np.sin(2 * gamma_r) ** 2
    CX = -CDlAF * np.cos(gamma_r) / den
    CY = CDt * np.sin(gamma_r) / den
    CK = kappa * (sH / (ALw / Loa)) * CY
    CN = (sL / Loa - 0.18 * (np.abs(gamma_r) - np.pi / 2)) * CY
    q = 0.5 * _RHO_AIR * V_r**2
    tau_w = np.array([q * CX * AFw, q * CY * ALw, q * CN * ALw * Loa])
    return tau_w, CX, CY, CK, CN
