"""Path following of the Skywalker X8 in wind.

Runs MSS ``SIMskywalkerX8.m`` with pymss_marine and draws its figures::

    python scripts/run_SIMskywalkerX8.py
    python scripts/run_SIMskywalkerX8.py --basename out/skywalkerX8 --no-display
"""

from _cli import arguments

from pymss_marine.craft.uav_sim import SIMskywalkerX8
from pymss_marine.plotting import plotSIMskywalkerX8

args = arguments(__doc__, T_final=90)
data = SIMskywalkerX8(
    T_final=args.T_final,
)
plotSIMskywalkerX8(data, basename=args.basename, display=args.display)
