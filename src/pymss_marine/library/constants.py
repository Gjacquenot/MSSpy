"""Physical constants ported from MSS ``LIBRARY/mssConstants.m``."""

from typing import NamedTuple


class Constants(NamedTuple):
    rho_water: float = 1025.0  # seawater density (kg/m^3)
    rho_air: float = 1.225  # air density (kg/m^3)
    g: float = 9.81  # standard gravity (m/s^2)


def mssConstants() -> Constants:
    """Return the constants used throughout MSS."""
    return Constants()
