"""Dynamic positioning of the semisubmersible.

Runs MSS ``SIMsemisub.m`` with msspy and draws its figures::

    python -m msspy SIMsemisub
    python -m msspy SIMsemisub --basename out/semisub --no-display
"""

from msspy.craft.ship_sim import SIMsemisub
from msspy.scripts._cli import run

SETTINGS = {}  # the defaults of the function


def main(argv=None):
    """Run the simulation with ``SETTINGS`` and the options of the command line."""
    return run(SIMsemisub, argv, SETTINGS)


if __name__ == "__main__":
    raise SystemExit(main())
