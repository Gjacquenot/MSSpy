"""Waypoint and depth control of the BlueROV2.

Runs MSS ``SIMblueROV2.m`` with pymss_marine and draws its figures::

    python scripts/run_SIMblueROV2.py
    python scripts/run_SIMblueROV2.py --basename out/blueROV2 --no-display
"""

from _cli import MatlabRng, arguments

from pymss_marine.craft.rov_sim import SIMblueROV2
from pymss_marine.plotting import plotSIMblueROV2

args = arguments(__doc__, T_final=250)
data = SIMblueROV2(
    T_final=args.T_final,
    rng=MatlabRng(1),  # the same waves as MATLAB
)
plotSIMblueROV2(data, basename=args.basename, display=args.display)
