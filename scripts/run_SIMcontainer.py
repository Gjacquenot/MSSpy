"""Heading control of the nonlinear and linear container ship.

Runs MSS ``SIMcontainer.m`` with pymss_marine and draws its figures::

    python scripts/run_SIMcontainer.py
    python scripts/run_SIMcontainer.py --basename out/container --no-display
"""

from _cli import arguments

from pymss_marine.craft.ship_sim import SIMcontainer
from pymss_marine.plotting import plotSIMcontainer

args = arguments(__doc__, T_final=600)
data = SIMcontainer(
    T_final=args.T_final,
)
plotSIMcontainer(data, basename=args.basename, display=args.display)
