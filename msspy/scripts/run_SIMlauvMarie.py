"""The LAUV Marie in waves and ocean currents.

Runs MSS ``SIMlauvMarie.m`` with msspy and draws its figures::

    python -m msspy SIMlauvMarie
    python -m msspy SIMlauvMarie --basename out/lauvMarie --no-display
"""

import numpy as np

from msspy.craft.auv_sim import SIMlauvMarie
from msspy.scripts._cli import run

SETTINGS = {
    "ControlFlag": 1,  # 1: depth and heading autopilots, 2: 3-D ALOS path following
    "Hs": 0.3,  # significant wave height (m)
    "w0": 2.7,  # wave peak frequency (rad/s)
    "beta_wave": np.deg2rad(140),  # wave direction
    "Vc": 0.3,  # current speed (m/s)
    "betaVc": np.deg2rad(20),  # current direction
    "vD_c": 0.1,  # vertical current speed (m/s)
}


def main(argv=None):
    """Run the simulation with ``SETTINGS`` and the options of the command line."""
    return run(SIMlauvMarie, argv, SETTINGS)


if __name__ == "__main__":
    raise SystemExit(main())
