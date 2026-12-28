"""Attitude estimation with the multiplicative extended Kalman filter.

Runs MSS ``SIMquatMEKF.m`` with pymss_marine and draws its figures::

    python -m pymss_marine SIMquatMEKF
    python -m pymss_marine SIMquatMEKF --basename out/quatMEKF --no-display
"""

from pymss_marine.ins.sim import SIMquatMEKF
from pymss_marine.scripts._cli import run

SETTINGS = {
    "headingFlag": 1,  # 1: 3-axis magnetometer, 2: compass
    "testSignalNo": 2,
}


def main(argv=None):
    """Run the simulation with ``SETTINGS`` and the options of the command line."""
    return run(SIMquatMEKF, argv, SETTINGS)


if __name__ == "__main__":
    raise SystemExit(main())
