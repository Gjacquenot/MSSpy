"""Physical constants ported from MSS ``LIBRARY/mssConstants.m``."""

from typing import NamedTuple


class Constants(NamedTuple):
    rho_water: float = 1025.0  # seawater density (kg/m^3)
    rho_air: float = 1.225  # air density (kg/m^3)
    g: float = 9.81  # standard gravity (m/s^2)


def mssConstants() -> Constants:
    """Return the constants used throughout MSS.

    MATLAB documentation
    --------------------
    From ``LIBRARY/mssConstants.m``:

    mssConstants returns common physical constants used by MSS.

    Output:
      constant.rho_water : Seawater density (kg/m^3)
      constant.rho_air   : Air density (kg/m^3)
      constant.g         : Standard gravity (m/s^2)

    Original author: Thor I. Fossen
    Date: 2026-10-09
    """
    return Constants()
