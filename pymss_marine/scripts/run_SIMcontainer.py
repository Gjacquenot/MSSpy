"""Heading control of the nonlinear and linear container ship.

Runs MSS ``SIMcontainer.m`` with pymss_marine and draws its figures::

    python -m pymss_marine SIMcontainer
    python -m pymss_marine SIMcontainer --basename out/container --no-display
"""

from pymss_marine.craft.ship_sim import SIMcontainer
from pymss_marine.scripts._cli import run

SETTINGS = {}  # the defaults of the function


def main(argv=None):
    """Run the simulation with ``SETTINGS`` and the options of the command line."""
    return run(SIMcontainer, argv, SETTINGS)


if __name__ == "__main__":
    raise SystemExit(main())
