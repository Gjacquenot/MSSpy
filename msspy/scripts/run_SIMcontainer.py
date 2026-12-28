"""Heading control of the nonlinear and linear container ship.

Runs MSS ``SIMcontainer.m`` with msspy and draws its figures::

    python -m msspy SIMcontainer
    python -m msspy SIMcontainer --basename out/container --no-display
"""

from msspy.craft.ship_sim import SIMcontainer
from msspy.scripts._cli import run

SETTINGS = {}  # the defaults of the function


def main(argv=None):
    """Run the simulation with ``SETTINGS`` and the options of the command line."""
    return run(SIMcontainer, argv, SETTINGS)


if __name__ == "__main__":
    raise SystemExit(main())
