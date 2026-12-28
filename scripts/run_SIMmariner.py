"""Heading autopilot or path following of the Mariner ship.

Runs MSS ``SIMmariner.m`` with pymss_marine and draws its figures::

    python scripts/run_SIMmariner.py
    python scripts/run_SIMmariner.py --basename out/mariner --no-display
"""

from _cli import arguments

from pymss_marine.craft.ship_sim import SIMmariner
from pymss_marine.plotting import plotSIMmariner

args = arguments(__doc__, T_final=3000)
data = SIMmariner(
    T_final=args.T_final,
    ControlFlag=2,  # 1: heading autopilot, 2: LOS path following
)
plotSIMmariner(data, basename=args.basename, display=args.display)
