"""Heave estimation with an INS aided by pressure.

Runs MSS ``SIMaidedINSheave.m`` with pymss_marine and draws its figures::

    python scripts/run_SIMaidedINSheave.py
    python scripts/run_SIMaidedINSheave.py --basename out/aidedINSheave --no-display
"""

from _cli import arguments

from pymss_marine.ins.sim import SIMaidedINSheave
from pymss_marine.plotting import plotSIMaidedINSheave

args = arguments(__doc__, T_final=200)
data = SIMaidedINSheave(
    T_final=args.T_final,
)
plotSIMaidedINSheave(data, basename=args.basename, display=args.display)
