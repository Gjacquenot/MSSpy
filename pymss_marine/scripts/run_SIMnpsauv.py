"""The Naval Postgraduate School AUV.

Runs MSS ``SIMnpsauv.m`` with pymss_marine and draws its figures::

    python -m pymss_marine SIMnpsauv
    python -m pymss_marine SIMnpsauv --basename out/npsauv --no-display
"""

from pymss_marine.craft.auv_sim import SIMnpsauv
from pymss_marine.scripts._cli import run

SETTINGS = {
    "ControlFlag": 2,  # 1: depth and heading autopilots, 2: 3-D ALOS path following
}


def main(argv=None):
    """Run the simulation with ``SETTINGS`` and the options of the command line."""
    return run(SIMnpsauv, argv, SETTINGS)


if __name__ == "__main__":
    raise SystemExit(main())
