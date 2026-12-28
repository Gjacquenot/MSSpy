"""Dynamic positioning of the semisubmersible.

Runs MSS ``SIMsemisub.m`` with pymss_marine and draws its figures::

    python scripts/run_SIMsemisub.py
    python scripts/run_SIMsemisub.py --basename out/semisub --no-display
"""

from _cli import arguments

from pymss_marine.craft.ship_sim import SIMsemisub
from pymss_marine.plotting import plotSIMsemisub

args = arguments(__doc__, T_final=200)
data = SIMsemisub(
    T_final=args.T_final,
)
plotSIMsemisub(data, basename=args.basename, display=args.display)
