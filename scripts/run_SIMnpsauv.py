"""The Naval Postgraduate School AUV.

Runs MSS ``SIMnpsauv.m`` with pymss_marine and draws its figures::

    python scripts/run_SIMnpsauv.py
    python scripts/run_SIMnpsauv.py --basename out/npsauv --no-display
"""

from _cli import arguments

from pymss_marine.craft.auv_sim import SIMnpsauv
from pymss_marine.plotting import plotSIMnpsauv

args = arguments(__doc__, T_final=1500)
data = SIMnpsauv(
    T_final=args.T_final,
    ControlFlag=2,  # 1: depth and heading autopilots, 2: 3-D ALOS path following
)
plotSIMnpsauv(data, basename=args.basename, display=args.display)
