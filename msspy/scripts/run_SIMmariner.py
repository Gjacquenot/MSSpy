"""Heading autopilot or path following of the Mariner ship.

Runs MSS ``SIMmariner.m`` with msspy and draws its figures::

    python -m msspy SIMmariner
    python -m msspy SIMmariner --basename out/mariner --no-display
"""

from msspy.craft.ship_sim import SIMmariner
from msspy.scripts._cli import run

SETTINGS = {
    "ControlFlag": 2,  # 1: heading autopilot, 2: LOS path following
}


def main(argv=None):
    """Run the simulation with ``SETTINGS`` and the options of the command line."""
    return run(SIMmariner, argv, SETTINGS)


if __name__ == "__main__":
    raise SystemExit(main())
