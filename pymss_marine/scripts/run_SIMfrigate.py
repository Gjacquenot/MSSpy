"""Heading autopilot of the frigate.

Runs MSS ``SIMfrigate.m`` with pymss_marine and draws its figures::

    python -m pymss_marine SIMfrigate
    python -m pymss_marine SIMfrigate --basename out/frigate --no-display
"""

from pymss_marine.craft.ship_sim import SIMfrigate
from pymss_marine.scripts._cli import run

SETTINGS = {}  # the defaults of the function


def main(argv=None):
    """Run the simulation with ``SETTINGS`` and the options of the command line."""
    return run(SIMfrigate, argv, SETTINGS)


if __name__ == "__main__":
    raise SystemExit(main())
