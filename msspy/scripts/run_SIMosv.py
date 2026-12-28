"""Dynamic positioning of the offshore supply vessel.

Runs MSS ``SIMosv.m`` with msspy and draws its figures::

    python -m msspy SIMosv
    python -m msspy SIMosv --basename out/osv --no-display

The default run takes about half a minute.
"""

from msspy.craft.ship_sim import SIMosv
from msspy.scripts._cli import run

SETTINGS = {
    "ALLOC": 1,  # 0: pseudoinverse with fixed azimuth angles, 1: optimal allocation
}


def main(argv=None):
    """Run the simulation with ``SETTINGS`` and the options of the command line."""
    return run(SIMosv, argv, SETTINGS)


if __name__ == "__main__":
    raise SystemExit(main())
