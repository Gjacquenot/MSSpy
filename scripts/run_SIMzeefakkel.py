"""Heading autopilot of the Zeefakkel.

Runs MSS ``SIMzeefakkel.m`` with pymss_marine and draws its figures::

    python scripts/run_SIMzeefakkel.py
    python scripts/run_SIMzeefakkel.py --basename out/zeefakkel --no-display
"""

from _cli import arguments

from pymss_marine.craft.ship_sim import SIMzeefakkel
from pymss_marine.plotting import plotSIMzeefakkel

args = arguments(__doc__, T_final=500)
data = SIMzeefakkel(
    T_final=args.T_final,
)
plotSIMzeefakkel(data, basename=args.basename, display=args.display)
