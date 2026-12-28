"""PD heading control of the Clarke (1983) ship model.

Runs MSS ``SIMclarke83.m`` with pymss_marine and draws its figures::

    python scripts/run_SIMclarke83.py
    python scripts/run_SIMclarke83.py --basename out/clarke83 --no-display
"""

from _cli import arguments

from pymss_marine.craft.ship_sim import SIMclarke83
from pymss_marine.plotting import plotSIMclarke83

args = arguments(__doc__, T_final=140)
data = SIMclarke83(
    T_final=args.T_final,
)
plotSIMclarke83(data, basename=args.basename, display=args.display)
