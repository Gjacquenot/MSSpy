"""Dynamic positioning of the offshore supply vessel.

Runs MSS ``SIMosv.m`` with pymss_marine and draws its figures::

    python scripts/run_SIMosv.py
    python scripts/run_SIMosv.py --basename out/osv --no-display

The default run takes about half a minute.
"""

from _cli import arguments

from pymss_marine.craft.ship_sim import SIMosv
from pymss_marine.plotting import plotSIMosv

args = arguments(__doc__, T_final=180)
data = SIMosv(
    T_final=args.T_final,
    ALLOC=1,  # 0: pseudoinverse with fixed azimuth angles, 1: optimal allocation
)
plotSIMosv(data, basename=args.basename, display=args.display)
