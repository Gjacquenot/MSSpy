"""Depth control of the deep submergence rescue vehicle.

Runs MSS ``SIMdsrv.m`` with pymss_marine and draws its figures::

    python -m pymss_marine SIMdsrv
    python -m pymss_marine SIMdsrv --basename out/dsrv --no-display
"""

from pymss_marine.craft.auv_sim import SIMdsrv
from pymss_marine.scripts._cli import run

SETTINGS = {}  # the defaults of the function


def main(argv=None):
    """Run the simulation with ``SETTINGS`` and the options of the command line."""
    return run(SIMdsrv, argv, SETTINGS)


if __name__ == "__main__":
    raise SystemExit(main())
