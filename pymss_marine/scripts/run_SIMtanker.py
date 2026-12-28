"""Heading control of the tanker.

Runs MSS ``SIMtanker.m`` with pymss_marine and draws its figures::

    python -m pymss_marine SIMtanker
    python -m pymss_marine SIMtanker --basename out/tanker --no-display
"""

from pymss_marine.craft.ship_sim import SIMtanker
from pymss_marine.scripts._cli import run

SETTINGS = {}  # the defaults of the function


def main(argv=None):
    """Run the simulation with ``SETTINGS`` and the options of the command line."""
    return run(SIMtanker, argv, SETTINGS)


if __name__ == "__main__":
    raise SystemExit(main())
