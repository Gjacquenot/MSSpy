"""Dynamic positioning of the offshore supply vessel.

Runs MSS ``SIMosv.m`` with pymss_marine and draws its figures::

    python -m pymss_marine SIMosv
    python -m pymss_marine SIMosv --basename out/osv --no-display

The default run takes about half a minute.
"""

from pymss_marine.craft.ship_sim import SIMosv
from pymss_marine.scripts._cli import run

SETTINGS = {
    "ALLOC": 1,  # 0: pseudoinverse with fixed azimuth angles, 1: optimal allocation
}


def main(argv=None):
    """Run the simulation with ``SETTINGS`` and the options of the command line."""
    return run(SIMosv, argv, SETTINGS)


if __name__ == "__main__":
    raise SystemExit(main())
