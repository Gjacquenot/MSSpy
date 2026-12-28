"""The Otter USV carrying a payload.

Runs MSS ``SIMotter.m`` with pymss_marine and draws its figures::

    python scripts/run_SIMotter.py
    python scripts/run_SIMotter.py --basename out/otter --no-display
"""

import numpy as np
from _cli import arguments

from pymss_marine.craft.usv_sim import SIMotter
from pymss_marine.plotting import plotSIMotter

args = arguments(__doc__, T_final=700)
data = SIMotter(
    T_final=args.T_final,
    ControlFlag=2,  # 1: heading, 2: ALOS, 3: ILOS, 4: ALOS on a Hermite spline
    useLegacy=False,  # use otter_legacy
    Vc=0.3,  # current speed (m/s)
    betaVc=np.deg2rad(30),  # current direction
    wavesEnabled=True,  # figures 5 to 7 need waves
    Hs=0.2,  # significant wave height (m)
    w0=3.0,  # wave peak frequency (rad/s)
    beta_wave=np.deg2rad(140),  # wave direction
)
plotSIMotter(data, basename=args.basename, display=args.display)
