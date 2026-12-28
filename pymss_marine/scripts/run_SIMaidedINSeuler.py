"""Aided INS with Euler angles.

Runs MSS ``SIMaidedINSeuler.m`` with pymss_marine and draws its figures::

    python -m pymss_marine SIMaidedINSeuler
    python -m pymss_marine SIMaidedINSeuler --basename out/aidedINSeuler --no-display
"""

from pymss_marine.ins.sim import SIMaidedINSeuler
from pymss_marine.scripts._cli import run

SETTINGS = {
    "attitudeMethod": "compass",  # or "ahrs"
    "aidingMethod": "position",  # or "position_velocity"
}


def main(argv=None):
    """Run the simulation with ``SETTINGS`` and the options of the command line."""
    return run(SIMaidedINSeuler, argv, SETTINGS)


if __name__ == "__main__":
    raise SystemExit(main())
