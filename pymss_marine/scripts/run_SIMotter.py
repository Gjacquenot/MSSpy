"""The Otter USV carrying a payload.

Runs MSS ``SIMotter.m`` with pymss_marine and draws its figures::

    python -m pymss_marine SIMotter
    python -m pymss_marine SIMotter --basename out/otter --no-display
"""

import numpy as np

from pymss_marine.craft.usv_sim import SIMotter
from pymss_marine.scripts._cli import run

SETTINGS = {
    "ControlFlag": 2,  # 1: heading, 2: ALOS, 3: ILOS, 4: ALOS on a Hermite spline
    "useLegacy": False,  # use otter_legacy
    "Vc": 0.3,  # current speed (m/s)
    "betaVc": np.deg2rad(30),  # current direction
    "wavesEnabled": True,  # figures 5 to 7 need waves
    "Hs": 0.2,  # significant wave height (m)
    "w0": 3.0,  # wave peak frequency (rad/s)
    "beta_wave": np.deg2rad(140),  # wave direction
}


def main(argv=None):
    """Run the simulation with ``SETTINGS`` and the options of the command line."""
    return run(SIMotter, argv, SETTINGS)


if __name__ == "__main__":
    raise SystemExit(main())
