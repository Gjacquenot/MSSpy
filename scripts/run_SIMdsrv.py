"""Depth control of the deep submergence rescue vehicle.

Runs MSS ``SIMdsrv.m`` with pymss_marine and draws its figures::

    python scripts/run_SIMdsrv.py
    python scripts/run_SIMdsrv.py --basename out/dsrv --no-display
"""

from _cli import arguments

from pymss_marine.craft.auv_sim import SIMdsrv
from pymss_marine.plotting import plotSIMdsrv

args = arguments(__doc__, T_final=1000)
data = SIMdsrv(
    T_final=args.T_final,
)
plotSIMdsrv(data, basename=args.basename, display=args.display)
