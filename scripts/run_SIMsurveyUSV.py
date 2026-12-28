"""Station keeping of the survey USV, without and with a gyro.

Runs MSS ``SIMsurveyUSV.m`` with pymss_marine and draws its figures::

    python scripts/run_SIMsurveyUSV.py
    python scripts/run_SIMsurveyUSV.py --basename out/surveyUSV --no-display
"""

from _cli import arguments

from pymss_marine.craft.usv_sim import SIMsurveyUSV
from pymss_marine.plotting import plotSIMsurveyUSV

args = arguments(__doc__, T_final=120)
data = SIMsurveyUSV(
    T_final=args.T_final,
)
plotSIMsurveyUSV(data, basename=args.basename, display=args.display)
