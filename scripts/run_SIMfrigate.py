"""Heading autopilot of the frigate.

Runs MSS ``SIMfrigate.m`` with pymss_marine and draws its figures::

    python scripts/run_SIMfrigate.py
    python scripts/run_SIMfrigate.py --basename out/frigate --no-display
"""

from _cli import arguments

from pymss_marine.craft.ship_sim import SIMfrigate
from pymss_marine.plotting import plotSIMfrigate

args = arguments(__doc__, T_final=300)
data = SIMfrigate(
    T_final=args.T_final,
)
plotSIMfrigate(data, basename=args.basename, display=args.display)
