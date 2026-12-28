"""Heading control of the tanker.

Runs MSS ``SIMtanker.m`` with msspy and draws its figures::

    python -m msspy SIMtanker
    python -m msspy SIMtanker --basename out/tanker --no-display
"""

from msspy.craft.ship_sim import SIMtanker
from msspy.scripts._cli import run

SETTINGS = {}  # the defaults of the function


def main(argv=None):
    """Run the simulation with ``SETTINGS`` and the options of the command line."""
    return run(SIMtanker, argv, SETTINGS)


if __name__ == "__main__":
    raise SystemExit(main())
