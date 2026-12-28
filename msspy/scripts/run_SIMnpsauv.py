"""The Naval Postgraduate School AUV.

Runs MSS ``SIMnpsauv.m`` with msspy and draws its figures::

    python -m msspy SIMnpsauv
    python -m msspy SIMnpsauv --basename out/npsauv --no-display
"""

from msspy.craft.auv_sim import SIMnpsauv
from msspy.scripts._cli import run

SETTINGS = {
    "ControlFlag": 2,  # 1: depth and heading autopilots, 2: 3-D ALOS path following
}


def main(argv=None):
    """Run the simulation with ``SETTINGS`` and the options of the command line."""
    return run(SIMnpsauv, argv, SETTINGS)


if __name__ == "__main__":
    raise SystemExit(main())
