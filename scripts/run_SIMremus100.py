"""The REMUS 100 AUV in waves and ocean currents.

Runs MSS ``SIMremus100.m`` with pymss_marine and draws its figures::

    python scripts/run_SIMremus100.py
    python scripts/run_SIMremus100.py --basename out/remus100 --no-display
"""

import numpy as np
from _cli import arguments

from pymss_marine.craft.auv_sim import SIMremus100
from pymss_marine.plotting import plotSIMremus100

args = arguments(__doc__, T_final=1400)
data = SIMremus100(
    T_final=args.T_final,
    ControlFlag=4,  # 1: PID heading, 2: SMC heading, 3: 2.5-D ALOS, 4: 3-D ALOS
    KinematicsFlag=2,  # 1: Euler angles, 2: unit quaternions
    Hs=1.0,  # significant wave height (m), 0 for calm water
    w0=1.5,  # wave peak frequency (rad/s)
    beta_wave=np.deg2rad(140),  # wave direction
    Vc=0.5,  # current speed (m/s)
    betaVc=np.deg2rad(30),  # current direction
    vD_c=0.1,  # vertical current speed (m/s)
    currentModel="stochastic",  # or "constant"
)
plotSIMremus100(data, basename=args.basename, display=args.display)
