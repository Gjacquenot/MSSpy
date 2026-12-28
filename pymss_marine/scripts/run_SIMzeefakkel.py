"""Heading autopilot of the Zeefakkel.

Runs MSS ``SIMzeefakkel.m`` with pymss_marine and draws its figures::

    python -m pymss_marine SIMzeefakkel
    python -m pymss_marine SIMzeefakkel --basename out/zeefakkel --no-display
"""

from pymss_marine.craft.ship_sim import SIMzeefakkel
from pymss_marine.scripts._cli import run

SETTINGS = {}  # the defaults of the function


def main(argv=None):
    """Run the simulation with ``SETTINGS`` and the options of the command line."""
    return run(SIMzeefakkel, argv, SETTINGS)


if __name__ == "__main__":
    raise SystemExit(main())
