"""Dynamic positioning of the Northern Clipper.

Runs MSS ``SIMnorthernClipper.m`` with pymss_marine and draws its figures::

    python scripts/run_SIMnorthernClipper.py
    python scripts/run_SIMnorthernClipper.py --basename out/northernClipper --no-display
"""

from _cli import arguments

from pymss_marine.craft.ship_sim import SIMnorthernClipper
from pymss_marine.plotting import plotSIMnorthernClipper

args = arguments(__doc__, T_final=500)
data = SIMnorthernClipper(
    T_final=args.T_final,
)
plotSIMnorthernClipper(data, basename=args.basename, display=args.display)
