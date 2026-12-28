"""Attitude estimation with the nonlinear quaternion observer.

Runs MSS ``SIMquatObserver.m`` with pymss_marine and draws its figures::

    python scripts/run_SIMquatObserver.py
    python scripts/run_SIMquatObserver.py --basename out/quatObserver --no-display
"""

from _cli import arguments

from pymss_marine.ins.sim import SIMquatObserver
from pymss_marine.plotting import plotSIMquatObserver

args = arguments(__doc__, T_final=60)
data = SIMquatObserver(
    T_final=args.T_final,
    headingFlag=1,  # 1: 3-axis magnetometer, 2: compass
    testSignalNo=2,
)
plotSIMquatObserver(data, basename=args.basename, display=args.display)
