"""PD heading control of the Clarke (1983) ship model.

Runs MSS ``SIMclarke83.m`` with pymss_marine and draws its figures::

    python -m pymss_marine SIMclarke83
    python -m pymss_marine SIMclarke83 --basename out/clarke83 --no-display
"""

from pymss_marine.craft.ship_sim import SIMclarke83
from pymss_marine.scripts._cli import run

SETTINGS = {}  # the defaults of the function


def main(argv=None):
    """Run the simulation with ``SETTINGS`` and the options of the command line."""
    return run(SIMclarke83, argv, SETTINGS)


if __name__ == "__main__":
    raise SystemExit(main())
