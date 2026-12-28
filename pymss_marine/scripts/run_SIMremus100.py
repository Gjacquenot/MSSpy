"""The REMUS 100 AUV in waves and ocean currents.

Runs MSS ``SIMremus100.m`` with pymss_marine and draws its figures::

    python -m pymss_marine SIMremus100
    python -m pymss_marine SIMremus100 --basename out/remus100 --no-display
"""

import numpy as np

from pymss_marine.craft.auv_sim import SIMremus100
from pymss_marine.scripts._cli import run

SETTINGS = {
    "ControlFlag": 4,  # 1: PID heading, 2: SMC heading, 3: 2.5-D ALOS, 4: 3-D ALOS
    "KinematicsFlag": 2,  # 1: Euler angles, 2: unit quaternions
    "Hs": 1.0,  # significant wave height (m), 0 for calm water
    "w0": 1.5,  # wave peak frequency (rad/s)
    "beta_wave": np.deg2rad(140),  # wave direction
    "Vc": 0.5,  # current speed (m/s)
    "betaVc": np.deg2rad(30),  # current direction
    "vD_c": 0.1,  # vertical current speed (m/s)
    "currentModel": "stochastic",  # or "constant"
}


def main(argv=None):
    """Run the simulation with ``SETTINGS`` and the options of the command line."""
    return run(SIMremus100, argv, SETTINGS)


if __name__ == "__main__":
    raise SystemExit(main())
