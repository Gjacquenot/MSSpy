"""Attitude estimation with the nonlinear quaternion observer.

Runs MSS ``SIMquatObserver.m`` with msspy and draws its figures::

    python -m msspy SIMquatObserver
    python -m msspy SIMquatObserver --basename out/quatObserver --no-display
"""

from msspy.ins.sim import SIMquatObserver
from msspy.scripts._cli import run

SETTINGS = {
    "headingFlag": 1,  # 1: 3-axis magnetometer, 2: compass
    "testSignalNo": 2,
}


def main(argv=None):
    """Run the simulation with ``SETTINGS`` and the options of the command line."""
    return run(SIMquatObserver, argv, SETTINGS)


if __name__ == "__main__":
    raise SystemExit(main())
