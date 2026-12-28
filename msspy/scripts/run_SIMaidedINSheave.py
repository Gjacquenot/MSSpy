"""Heave estimation with an INS aided by pressure.

Runs MSS ``SIMaidedINSheave.m`` with msspy and draws its figures::

    python -m msspy SIMaidedINSheave
    python -m msspy SIMaidedINSheave --basename out/aidedINSheave --no-display
"""

from msspy.ins.sim import SIMaidedINSheave
from msspy.scripts._cli import run

SETTINGS = {}  # the defaults of the function


def main(argv=None):
    """Run the simulation with ``SETTINGS`` and the options of the command line."""
    return run(SIMaidedINSheave, argv, SETTINGS)


if __name__ == "__main__":
    raise SystemExit(main())
