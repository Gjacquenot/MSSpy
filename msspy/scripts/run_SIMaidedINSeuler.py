"""Aided INS with Euler angles.

Runs MSS ``SIMaidedINSeuler.m`` with msspy and draws its figures::

    python -m msspy SIMaidedINSeuler
    python -m msspy SIMaidedINSeuler --basename out/aidedINSeuler --no-display
"""

from msspy.ins.sim import SIMaidedINSeuler
from msspy.scripts._cli import run

SETTINGS = {
    "attitudeMethod": "compass",  # or "ahrs"
    "aidingMethod": "position",  # or "position_velocity"
}


def main(argv=None):
    """Run the simulation with ``SETTINGS`` and the options of the command line."""
    return run(SIMaidedINSeuler, argv, SETTINGS)


if __name__ == "__main__":
    raise SystemExit(main())
