"""Depth control of the deep submergence rescue vehicle.

Runs MSS ``SIMdsrv.m`` with msspy and draws its figures::

    python -m msspy SIMdsrv
    python -m msspy SIMdsrv --basename out/dsrv --no-display
"""

from msspy.craft.auv_sim import SIMdsrv
from msspy.scripts._cli import run

SETTINGS = {}  # the defaults of the function


def main(argv=None):
    """Run the simulation with ``SETTINGS`` and the options of the command line."""
    return run(SIMdsrv, argv, SETTINGS)


if __name__ == "__main__":
    raise SystemExit(main())
