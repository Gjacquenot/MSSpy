"""Pose and joint control of the Eelume snake robot.

Runs MSS ``SIMeelume.m`` with pymss_marine and draws its figures::

    python scripts/run_SIMeelume.py
    python scripts/run_SIMeelume.py --basename out/eelume --no-display

The default run takes several minutes.
"""

from _cli import arguments

from pymss_marine.craft.snake_sim import SIMeelume
from pymss_marine.plotting import plotSIMeelume

args = arguments(__doc__, T_final=500)
data = SIMeelume(
    T_final=args.T_final,
)
plotSIMeelume(data, basename=args.basename, display=args.display)
