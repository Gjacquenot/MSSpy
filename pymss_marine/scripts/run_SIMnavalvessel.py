"""Heading control of the multipurpose naval vessel.

Runs MSS ``SIMnavalvessel.m`` with pymss_marine and draws its figures::

    python -m pymss_marine SIMnavalvessel
    python -m pymss_marine SIMnavalvessel --basename out/navalvessel --no-display
"""

from pymss_marine.craft.ship_sim import SIMnavalvessel
from pymss_marine.scripts._cli import run

SETTINGS = {}  # the defaults of the function


def main(argv=None):
    """Run the simulation with ``SETTINGS`` and the options of the command line."""
    return run(SIMnavalvessel, argv, SETTINGS)


if __name__ == "__main__":
    raise SystemExit(main())
