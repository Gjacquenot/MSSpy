"""Attitude estimation with the nonlinear quaternion observer.

Runs MSS ``SIMquatObserver.m`` with pymss_marine and draws its figures::

    python -m pymss_marine SIMquatObserver
    python -m pymss_marine SIMquatObserver --basename out/quatObserver --no-display
"""

from pymss_marine.ins.sim import SIMquatObserver
from pymss_marine.scripts._cli import run

SETTINGS = {
    "headingFlag": 1,  # 1: 3-axis magnetometer, 2: compass
    "testSignalNo": 2,
}


def main(argv=None):
    """Run the simulation with ``SETTINGS`` and the options of the command line."""
    return run(SIMquatObserver, argv, SETTINGS)


if __name__ == "__main__":
    raise SystemExit(main())
