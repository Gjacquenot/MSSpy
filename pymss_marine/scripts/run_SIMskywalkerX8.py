"""Path following of the Skywalker X8 in wind.

Runs MSS ``SIMskywalkerX8.m`` with pymss_marine and draws its figures::

    python -m pymss_marine SIMskywalkerX8
    python -m pymss_marine SIMskywalkerX8 --basename out/skywalkerX8 --no-display
"""

from pymss_marine.craft.uav_sim import SIMskywalkerX8
from pymss_marine.scripts._cli import run

SETTINGS = {}  # the defaults of the function


def main(argv=None):
    """Run the simulation with ``SETTINGS`` and the options of the command line."""
    return run(SIMskywalkerX8, argv, SETTINGS)


if __name__ == "__main__":
    raise SystemExit(main())
