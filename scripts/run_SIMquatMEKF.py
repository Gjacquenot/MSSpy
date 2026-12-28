"""Attitude estimation with the multiplicative extended Kalman filter.

Runs MSS ``SIMquatMEKF.m`` with pymss_marine and draws its figures::

    python scripts/run_SIMquatMEKF.py
    python scripts/run_SIMquatMEKF.py --basename out/quatMEKF --no-display
"""

from _cli import arguments

from pymss_marine.ins.sim import SIMquatMEKF
from pymss_marine.plotting import plotSIMquatMEKF

args = arguments(__doc__, T_final=60)
data = SIMquatMEKF(
    T_final=args.T_final,
    headingFlag=1,  # 1: 3-axis magnetometer, 2: compass
    testSignalNo=2,
)
plotSIMquatMEKF(data, basename=args.basename, display=args.display)
