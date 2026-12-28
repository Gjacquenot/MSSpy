"""Heading autopilot of the Zeefakkel.

Runs MSS ``SIMzeefakkel.m`` with msspy and draws its figures::

    python -m msspy SIMzeefakkel
    python -m msspy SIMzeefakkel --basename out/zeefakkel --no-display
"""

from msspy.craft.ship_sim import SIMzeefakkel
from msspy.scripts._cli import run

SETTINGS = {}  # the defaults of the function


def main(argv=None):
    """Run the simulation with ``SETTINGS`` and the options of the command line."""
    return run(SIMzeefakkel, argv, SETTINGS)


if __name__ == "__main__":
    raise SystemExit(main())
