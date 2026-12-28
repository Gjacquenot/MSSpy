"""A vessel in waves and current, under DP or heading control.

Runs MSS ``SIMhydroVessel.m`` with pymss_marine and draws its figures::

    python -m pymss_marine SIMhydroVessel
    python -m pymss_marine SIMhydroVessel --vessel s175.mat --basename out/s175

The setup window of MATLAB is replaced by ``hydroVesselConfig``.
"""

from pymss_marine.craft.hydrovessel_sim import SIMhydroVessel
from pymss_marine.hydro.config import hydroVesselConfig
from pymss_marine.scripts._cli import run


def simulation(vessel: str = "supply.mat", T_final: float | None = None, *, rng=None):
    """A vessel in waves and current, under DP or heading control."""
    # supply.mat, s175.mat, tanker.mat, semisub.mat, fpso.mat, LAUV_marie.mat, ...
    cfg = hydroVesselConfig(vessel)
    if T_final is not None:
        cfg["simulation"]["T_final"] = T_final
    # cfg["control"]["mode"] = "headingAutopilot"  # or "DPsystem"
    # cfg["environment"]["Hs"] = 2.0  # significant wave height (m)
    return SIMhydroVessel(cfg, rng=rng)


def main(argv=None):
    """Run the simulation with the options of the command line."""
    return run(simulation, argv, name="SIMhydroVessel")


if __name__ == "__main__":
    raise SystemExit(main())
