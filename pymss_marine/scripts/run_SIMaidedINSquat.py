"""Aided INS with a unit quaternion.

Runs MSS ``SIMaidedINSquat.m`` with pymss_marine and draws its figures::

    python -m pymss_marine SIMaidedINSquat
    python -m pymss_marine SIMaidedINSquat --basename out/aidedINSquat --no-display
"""

from pymss_marine.ins.sim import SIMaidedINSquat
from pymss_marine.scripts._cli import run

SETTINGS = {
    "attitudeFlag": 2,  # 1: compass, 2: magnetometer
    "velFlag": False,  # velocity aiding
    "applicationFlag": False,  # gravity reference vector, for small roll and pitch
    "pseudoFlag": False,  # pseudo measurement of the sea level
}


def main(argv=None):
    """Run the simulation with ``SETTINGS`` and the options of the command line."""
    return run(SIMaidedINSquat, argv, SETTINGS)


if __name__ == "__main__":
    raise SystemExit(main())
