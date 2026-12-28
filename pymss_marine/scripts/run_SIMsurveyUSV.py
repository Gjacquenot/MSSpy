"""Station keeping of the survey USV, without and with a gyro.

Runs MSS ``SIMsurveyUSV.m`` with pymss_marine and draws its figures::

    python -m pymss_marine SIMsurveyUSV
    python -m pymss_marine SIMsurveyUSV --basename out/surveyUSV --no-display
"""

from pymss_marine.craft.usv_sim import SIMsurveyUSV
from pymss_marine.scripts._cli import run

SETTINGS = {}  # the defaults of the function


def main(argv=None):
    """Run the simulation with ``SETTINGS`` and the options of the command line."""
    return run(SIMsurveyUSV, argv, SETTINGS)


if __name__ == "__main__":
    raise SystemExit(main())
