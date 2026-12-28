"""Station keeping of the survey USV, without and with a gyro.

Runs MSS ``SIMsurveyUSV.m`` with msspy and draws its figures::

    python -m msspy SIMsurveyUSV
    python -m msspy SIMsurveyUSV --basename out/surveyUSV --no-display
"""

from msspy.craft.usv_sim import SIMsurveyUSV
from msspy.scripts._cli import run

SETTINGS = {}  # the defaults of the function


def main(argv=None):
    """Run the simulation with ``SETTINGS`` and the options of the command line."""
    return run(SIMsurveyUSV, argv, SETTINGS)


if __name__ == "__main__":
    raise SystemExit(main())
