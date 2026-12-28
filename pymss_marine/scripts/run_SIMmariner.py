"""Heading autopilot or path following of the Mariner ship.

Runs MSS ``SIMmariner.m`` with pymss_marine and draws its figures::

    python -m pymss_marine SIMmariner
    python -m pymss_marine SIMmariner --basename out/mariner --no-display
"""

from pymss_marine.craft.ship_sim import SIMmariner
from pymss_marine.scripts._cli import run

SETTINGS = {
    "ControlFlag": 2,  # 1: heading autopilot, 2: LOS path following
}


def main(argv=None):
    """Run the simulation with ``SETTINGS`` and the options of the command line."""
    return run(SIMmariner, argv, SETTINGS)


if __name__ == "__main__":
    raise SystemExit(main())
