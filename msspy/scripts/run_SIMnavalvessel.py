"""Heading control of the multipurpose naval vessel.

Runs MSS ``SIMnavalvessel.m`` with msspy and draws its figures::

    python -m msspy SIMnavalvessel
    python -m msspy SIMnavalvessel --basename out/navalvessel --no-display
"""

from msspy.craft.ship_sim import SIMnavalvessel
from msspy.scripts._cli import run

SETTINGS = {}  # the defaults of the function


def main(argv=None):
    """Run the simulation with ``SETTINGS`` and the options of the command line."""
    return run(SIMnavalvessel, argv, SETTINGS)


if __name__ == "__main__":
    raise SystemExit(main())
