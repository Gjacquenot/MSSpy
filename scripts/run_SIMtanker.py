"""Heading control of the tanker.

Runs MSS ``SIMtanker.m`` with pymss_marine and draws its figures::

    python scripts/run_SIMtanker.py
    python scripts/run_SIMtanker.py --basename out/tanker --no-display
"""

from _cli import arguments

from pymss_marine.craft.ship_sim import SIMtanker
from pymss_marine.plotting import plotSIMtanker

args = arguments(__doc__, T_final=2000)
data = SIMtanker(
    T_final=args.T_final,
)
plotSIMtanker(data, basename=args.basename, display=args.display)
