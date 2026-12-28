"""Aided INS with Euler angles.

Runs MSS ``SIMaidedINSeuler.m`` with pymss_marine and draws its figures::

    python scripts/run_SIMaidedINSeuler.py
    python scripts/run_SIMaidedINSeuler.py --basename out/aidedINSeuler --no-display
"""

from _cli import arguments

from pymss_marine.ins.sim import SIMaidedINSeuler
from pymss_marine.plotting import plotSIMaidedINSeuler

args = arguments(__doc__, T_final=100)
data = SIMaidedINSeuler(
    T_final=args.T_final,
    attitudeMethod="compass",  # or "ahrs"
    aidingMethod="position",  # or "position_velocity"
)
plotSIMaidedINSeuler(data, basename=args.basename, display=args.display)
