"""Aided INS with a unit quaternion.

Runs MSS ``SIMaidedINSquat.m`` with pymss_marine and draws its figures::

    python scripts/run_SIMaidedINSquat.py
    python scripts/run_SIMaidedINSquat.py --basename out/aidedINSquat --no-display
"""

from _cli import arguments

from pymss_marine.ins.sim import SIMaidedINSquat
from pymss_marine.plotting import plotSIMaidedINSquat

args = arguments(__doc__, T_final=60)
data = SIMaidedINSquat(
    T_final=args.T_final,
    attitudeFlag=2,  # 1: compass, 2: magnetometer
    velFlag=False,  # velocity aiding
    applicationFlag=False,  # gravity reference vector, for small roll and pitch
    pseudoFlag=False,  # pseudo measurement of the sea level
)
plotSIMaidedINSquat(data, basename=args.basename, display=args.display)
