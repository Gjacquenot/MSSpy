"""Dynamic positioning of the Northern Clipper.

Runs MSS ``SIMnorthernClipper.m`` with msspy and draws its figures::

    python -m msspy SIMnorthernClipper
    python -m msspy SIMnorthernClipper --basename out/clipper --no-display
"""

from msspy.craft.ship_sim import SIMnorthernClipper
from msspy.scripts._cli import run

SETTINGS = {}  # the defaults of the function


def main(argv=None):
    """Run the simulation with ``SETTINGS`` and the options of the command line."""
    return run(SIMnorthernClipper, argv, SETTINGS)


if __name__ == "__main__":
    raise SystemExit(main())
