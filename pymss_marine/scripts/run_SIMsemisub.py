"""Dynamic positioning of the semisubmersible.

Runs MSS ``SIMsemisub.m`` with pymss_marine and draws its figures::

    python -m pymss_marine SIMsemisub
    python -m pymss_marine SIMsemisub --basename out/semisub --no-display
"""

from pymss_marine.craft.ship_sim import SIMsemisub
from pymss_marine.scripts._cli import run

SETTINGS = {}  # the defaults of the function


def main(argv=None):
    """Run the simulation with ``SETTINGS`` and the options of the command line."""
    return run(SIMsemisub, argv, SETTINGS)


if __name__ == "__main__":
    raise SystemExit(main())
