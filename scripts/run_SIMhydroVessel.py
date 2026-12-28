"""A vessel in waves and current, under DP or heading control.

Runs MSS ``SIMhydroVessel.m`` with pymss_marine and draws its figures::

    python scripts/run_SIMhydroVessel.py
    python scripts/run_SIMhydroVessel.py --basename figures/supply --no-display

The setup window of MATLAB is replaced by ``hydroVesselConfig``.
"""

from _cli import arguments

from pymss_marine.craft.hydrovessel_sim import SIMhydroVessel
from pymss_marine.hydro.config import hydroVesselConfig
from pymss_marine.plotting import plotSIMhydroVessel

args = arguments(__doc__)

# supply.mat, s175.mat, tanker.mat, semisub.mat, fpso.mat, LAUV_marie.mat, ...
cfg = hydroVesselConfig("supply.mat")
if args.T_final is not None:
    cfg["simulation"]["T_final"] = args.T_final
# cfg["control"]["mode"] = "headingAutopilot"  # or "DPsystem"
# cfg["environment"]["Hs"] = 2.0  # significant wave height (m)

plotSIMhydroVessel(SIMhydroVessel(cfg), basename=args.basename, display=args.display)
