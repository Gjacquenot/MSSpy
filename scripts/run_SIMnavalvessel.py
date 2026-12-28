"""Heading control of the multipurpose naval vessel.

Runs MSS ``SIMnavalvessel.m`` with pymss_marine and draws its figures::

    python scripts/run_SIMnavalvessel.py
    python scripts/run_SIMnavalvessel.py --basename out/navalvessel --no-display
"""

from _cli import arguments

from pymss_marine.craft.ship_sim import SIMnavalvessel
from pymss_marine.plotting import plotSIMnavalvessel

args = arguments(__doc__, T_final=600)
data = SIMnavalvessel(
    T_final=args.T_final,
)
plotSIMnavalvessel(data, basename=args.basename, display=args.display)
