"""Functions ported from MSS ``INS/functions``."""

import numpy as np


def gravity(mu: float) -> float:
    """WGS-84 acceleration of gravity (m/s^2) at latitude ``mu`` (rad).

    MATLAB documentation
    --------------------
    From ``INS/functions/gravity.m``:

    g = gravity(mu) computes the acceleration of gravity (m/s^2) as a function
    of latitude mu (rad) using the WGS-84 ellipsoid parameters.

    Input:  mu  latitude (rad)

    Reference:
      National Geospatial-Intelligence Agency (2014). Department of Defense
      World Geodetic System 1984: Its Definition and Relationships with Local
      Geodetic Systems. NGA.STND.0036_1.0.0_WGS84, Tables 3.5 and 3.6.

    Original author: Thor I. Fossen
    Date:      19th February 2020
    Revisions:
      2026-11-08 : Updated WGS-84 normal gravity coefficients to the NGA (2014) values.
    """
    s2 = np.sin(mu) ** 2
    return (
        9.7803253359
        * (1 + 0.001931852652458 * s2)
        / np.sqrt(1 - 0.006694379990141 * s2)
    )
