"""The LAUV Marie in waves and ocean currents.

Runs MSS ``SIMlauvMarie.m`` with pymss_marine and draws its figures::

    python scripts/run_SIMlauvMarie.py
    python scripts/run_SIMlauvMarie.py --basename out/lauvMarie --no-display
"""

import numpy as np
from _cli import arguments

from pymss_marine.craft.auv_sim import SIMlauvMarie
from pymss_marine.plotting import plotSIMlauvMarie

args = arguments(__doc__, T_final=1000)
data = SIMlauvMarie(
    T_final=args.T_final,
    ControlFlag=1,  # 1: depth and heading autopilots, 2: 3-D ALOS path following
    Hs=0.3,  # significant wave height (m)
    w0=2.7,  # wave peak frequency (rad/s)
    beta_wave=np.deg2rad(140),  # wave direction
    Vc=0.3,  # current speed (m/s)
    betaVc=np.deg2rad(20),  # current direction
    vD_c=0.1,  # vertical current speed (m/s)
)
plotSIMlauvMarie(data, basename=args.basename, display=args.display)
