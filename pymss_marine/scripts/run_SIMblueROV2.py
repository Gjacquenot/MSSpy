"""Waypoint and depth control of the BlueROV2.

Runs MSS ``SIMblueROV2.m`` with pymss_marine and draws its figures::

    python -m pymss_marine SIMblueROV2
    python -m pymss_marine SIMblueROV2 --basename out/blueROV2 --no-display
"""

from pymss_marine.craft.rov_sim import SIMblueROV2
from pymss_marine.scripts._cli import MatlabRng, run

SETTINGS = {
    "rng": lambda: MatlabRng(1),  # the same waves as MATLAB
}


def main(argv=None):
    """Run the simulation with ``SETTINGS`` and the options of the command line."""
    return run(SIMblueROV2, argv, SETTINGS)


if __name__ == "__main__":
    raise SystemExit(main())
