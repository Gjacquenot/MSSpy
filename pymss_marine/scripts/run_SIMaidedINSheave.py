"""Heave estimation with an INS aided by pressure.

Runs MSS ``SIMaidedINSheave.m`` with pymss_marine and draws its figures::

    python -m pymss_marine SIMaidedINSheave
    python -m pymss_marine SIMaidedINSheave --basename out/aidedINSheave --no-display
"""

from pymss_marine.ins.sim import SIMaidedINSheave
from pymss_marine.scripts._cli import run

SETTINGS = {}  # the defaults of the function


def main(argv=None):
    """Run the simulation with ``SETTINGS`` and the options of the command line."""
    return run(SIMaidedINSheave, argv, SETTINGS)


if __name__ == "__main__":
    raise SystemExit(main())
