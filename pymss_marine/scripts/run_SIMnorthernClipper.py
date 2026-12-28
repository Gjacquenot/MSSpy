"""Dynamic positioning of the Northern Clipper.

Runs MSS ``SIMnorthernClipper.m`` with pymss_marine and draws its figures::

    python -m pymss_marine SIMnorthernClipper
    python -m pymss_marine SIMnorthernClipper --basename out/clipper --no-display
"""

from pymss_marine.craft.ship_sim import SIMnorthernClipper
from pymss_marine.scripts._cli import run

SETTINGS = {}  # the defaults of the function


def main(argv=None):
    """Run the simulation with ``SETTINGS`` and the options of the command line."""
    return run(SIMnorthernClipper, argv, SETTINGS)


if __name__ == "__main__":
    raise SystemExit(main())
