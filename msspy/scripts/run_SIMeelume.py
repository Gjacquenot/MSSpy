"""Pose and joint control of the Eelume snake robot.

Runs MSS ``SIMeelume.m`` with msspy and draws its figures::

    python -m msspy SIMeelume
    python -m msspy SIMeelume --basename out/eelume --no-display

The default run takes several minutes.
"""

from msspy.craft.snake_sim import SIMeelume
from msspy.scripts._cli import run

SETTINGS = {}  # the defaults of the function


def main(argv=None):
    """Run the simulation with ``SETTINGS`` and the options of the command line."""
    return run(SIMeelume, argv, SETTINGS)


if __name__ == "__main__":
    raise SystemExit(main())
