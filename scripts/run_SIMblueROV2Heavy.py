"""Waypoint and depth control of the BlueROV2 Heavy.

Runs MSS ``SIMblueROV2Heavy.m`` with pymss_marine and draws its figures::

    python scripts/run_SIMblueROV2Heavy.py
    python scripts/run_SIMblueROV2Heavy.py --basename out/blueROV2Heavy --no-display
"""

from _cli import MatlabRng, arguments

from pymss_marine.craft.rov_sim import SIMblueROV2Heavy
from pymss_marine.plotting import plotSIMblueROV2Heavy

args = arguments(__doc__, T_final=250)
data = SIMblueROV2Heavy(
    T_final=args.T_final,
    rng=MatlabRng(1),  # the same waves as MATLAB
)
plotSIMblueROV2Heavy(data, basename=args.basename, display=args.display)
