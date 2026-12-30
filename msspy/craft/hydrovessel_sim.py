"""6-DOF vessel simulation in waves and current, from MSS ``SIMhydroVessel.m``.

``SIMhydroVessel`` takes its settings from ``hydroVesselConfig``, and
``plotSIMhydroVessel`` draws the figures. The setup window of MATLAB, which calls
``runCase``, is ``msspy.hydro.gui.guiSIMhydroVessel``.
"""

from collections.abc import Mapping
from pathlib import Path

import numpy as np

from .._simulation import RandomSource, records, time_vector
from ..gnc.control import PIDnonlinearMIMO, headingAutopilot
from ..hydro.config import hydroVesselConfig
from ..hydro.maneuvering import computeManeuveringModel
from ..hydro.vessels import displayHydroData, hydrodynamicReference, loadVessel
from ..library.kinematics import ssa
from ..library.modeling import modalFromMDG
from ..library.numerical_methods import rk4
from ..library.plotting import (
    BLUE,
    Figure,
    figures,
    legend,
    panel,
    sea_state,
    stack,
    wave_spectrum,
)
from ..library.wave_response import waveDriftRAO, waveForceRAO, waveInitialization
from . import run_module
from .hydrovessel import hydroVessel


def SIMhydroVessel(
    cfg: Mapping | str | Path = "supply.mat", *, rng: RandomSource | None = None
) -> dict:
    """Simulate a vessel under DP or heading control.

    ``cfg`` is a vessel data file or the output of ``hydroVesselConfig``. The
    wave phases are drawn from ``rng``, by default a generator seeded with 1.

    Fields: ``time``, ``eta``, ``nu``, ``tau``, ``tau_wave1``, ``tau_wave2`` and
    ``waveElevation``, and the ``environment`` and ``vessel`` used.

    MATLAB documentation
    --------------------
    From ``CRAFT/SIMhydroVessel.m``:

    The function simulates a selected WAMIT or Capytaine vessel model using
    power-based constant hydrodynamic matrices, 1st-order force RAOs, and
    second-order mean wave-drift coefficients. The
    control system can be chosen as a nonlinear MIMO PID controller for DP or a
    heading autopilot for transit. Vessel-specific defaults are defined by
    hydroVesselConfig.m and can be edited in the setup window between runs.
    waveForceRAO accumulates signed encounter phase during changes in speed
    and heading, consistent with Fossen (2027), Chapter 10.
    Preliminary simulations use the hydrodynamic reference as their CO:
    CG for MSS-Capytaine and the waterline for WAMIT.

    Reference:
      Fossen, T. I. (2027). Handbook of Marine Craft Hydrodynamics and Motion
      Control, 3rd ed., John Wiley & Sons Ltd., Chichester, UK.

    Original author: Thor I. Fossen
    Date:      2026-10-04
    Revisions:
      2026-10-26: Accumulate signed encounter phase in waveForceRAO during
                  maneuvering, consistent with Chapter 10.
      2026-11-14: Add second-order mean wave-drift loads.
    """
    if not isinstance(cfg, Mapping):
        cfg = hydroVesselConfig(cfg)
    mode = cfg["control"]["mode"]
    if mode not in ("headingAutopilot", "DPsystem"):
        raise ValueError(f"Unsupported control system: {mode}")
    rng = np.random.default_rng(1) if rng is None else rng

    matFile = cfg["vessel"]["matFile"]
    vessel = loadVessel(matFile)
    damping = cfg["damping"]
    for key, value in zip(
        ("kappa_4", "kappa_5", "kappa_6"), damping["nonlinear_456"], strict=True
    ):
        vessel[key] = value

    environment, waveModel = waveInitialization(vessel, cfg["environment"], rng=rng)
    MRB = np.array(vessel["MRB"], dtype=float)
    if (
        vessel["main"]["name"].lower() == "tanker"
        and MRB[2, 4] != 0
        and MRB[1, 5] == 0
        and MRB[5, 1] == 0
    ):
        MRB[1, 5] = MRB[5, 1] = -MRB[2, 4]
        vessel["MRB"] = MRB

    if "T_1236" in damping:
        aperiodicDamping, delta_zeta = damping["T_1236"], damping["delta_zeta_45"]
    else:
        aperiodicDamping, delta_zeta = damping["T_126"], damping["delta_zeta_345"]
    vessel = computeManeuveringModel(
        vessel, environment["w0"], aperiodicDamping, delta_zeta
    )

    h = cfg["simulation"]["h"]
    dp, heading = cfg["control"]["dp"], cfg["control"]["heading"]
    controller = PIDnonlinearMIMO() if mode == "DPsystem" else headingAutopilot()
    data = records(
        time_vector(cfg["simulation"]["T_final"], h),
        eta=6,
        nu=6,
        tau=6,
        tau_wave1=6,
        tau_wave2=6,
        waveElevation=1,
    )
    x = np.concatenate((cfg["initial"]["nu"], cfg["initial"]["eta"]))
    tau_wave1, tau_wave2 = np.zeros(6), np.zeros(6)
    waveElevation = 0.0
    nextRAOtime = 0.0
    eta_ref, psi_ref = dp["eta_ref"], heading["psi_ref"]
    for i, t in enumerate(data["time"]):
        nu, eta = x[:6], x[6:]
        if t > cfg["control"]["setpointChangeTime"]:
            eta_ref, psi_ref = dp["eta_ref_after"], heading["psi_ref_after"]

        if mode == "DPsystem":
            tau = controller(
                eta,
                nu,
                eta_ref,
                np.diag(np.diag(vessel["M"])),
                np.diag(dp["wn"]),
                np.diag(dp["zeta"]),
                dp["T_f"],
                h,
            )
        else:
            tauN = controller(
                eta[5],
                nu[5],
                psi_ref,
                heading["r_max"],
                vessel["M"][5, 5],
                heading["wn"],
                heading["zeta"],
                h,
            )
            tau = np.array([heading["tauX"], 0, 0, 0, 0, tauN])

        updateTime = t + 10 * np.spacing(max(1, t))
        if updateTime >= nextRAOtime:
            tau_wave1, waveElevation, waveModel = waveForceRAO(
                t,
                waveModel,
                np.hypot(nu[0], nu[1]),
                eta[5],
                environment["beta_wave"],
            )
            if waveModel.hasDriftRAO:
                tau_wave2, waveModel = waveDriftRAO(
                    waveModel, eta[5], environment["beta_wave"]
                )
            period = cfg["RAO_update_period"]
            nextRAOtime = (np.floor(updateTime / period) + 1) * period

        for name, value in (
            ("eta", eta),
            ("nu", nu),
            ("tau", tau),
            ("tau_wave1", tau_wave1),
            ("tau_wave2", tau_wave2),
            ("waveElevation", waveElevation),
        ):
            data[name][i] = value
        tau_ext = tau + tau_wave1 + tau_wave2
        x = rk4(
            hydroVessel,
            h,
            x,
            tau_ext,
            vessel,
            environment["Vc"],
            environment["betaVc"],
        )
    data.update(environment=environment, vessel=vessel)
    return data


def _from_vessel_file(
    vessel: str = "supply.mat",
    T_final: float | None = None,
    *,
    rng: RandomSource | None = None,
) -> dict:
    """A vessel in waves and current, under DP or heading control.

    The settings are the preset of the vessel; ``guiSIMhydroVessel`` opens the
    window in which they are edited.

    Parameters
    ----------
    vessel
        Vessel data file: supply.mat, s175.mat, tanker.mat,
        semisub.mat, fpso.mat, testShip.mat or LAUV_marie.mat.
        supply.mat and semisub.mat run under DP, the others under heading control.
    T_final
        Simulated time (s). Without it, the time set for the vessel,
        from 180 to 600 s.
    """
    # supply.mat, s175.mat, tanker.mat, semisub.mat, fpso.mat, LAUV_marie.mat, ...
    cfg = hydroVesselConfig(vessel)
    if T_final is not None:
        cfg["simulation"]["T_final"] = T_final
    # cfg["control"]["mode"] = "headingAutopilot"  # or "DPsystem"
    # cfg["environment"]["Hs"] = 2.0  # significant wave height (m)
    return SIMhydroVessel(cfg, rng=rng)


_DOF = ("Surge (N)", "Sway (N)", "Heave (N)")
_DOF += ("Roll (Nm)", "Pitch (Nm)", "Yaw (Nm)")


def plotSIMhydroVessel(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Plot motion, control forces, wave loads and waves of ``SIMhydroVessel``."""
    t, eta, nu = data["time"], data["eta"], data["nu"]
    environment = data["environment"]
    angles = np.rad2deg(ssa(eta[:, 3:6]))
    with figures(basename, display) as new:
        figure = new(1, "Position and attitude", (11, 10))
        axes = panel(
            figure,
            3,
            2,
            1,
            xlabel="East (m)",
            ylabel="North (m)",
            title="North-East positions (m)",
        )
        axes.plot(eta[:, 1], eta[:, 0])
        axes = panel(figure, 3, 2, 2, xlabel="Time (s)", title="Down position (m)")
        axes.plot(t, eta[:, 2])
        axes.invert_yaxis()  # Down is positive
        axes = panel(
            figure,
            3,
            2,
            (3, 4),
            xlabel="Time (s)",
            title="Roll and pitch angles (deg)",
        )
        axes.plot(t, angles[:, 0], label="Roll angle (deg)")
        axes.plot(t, angles[:, 1], label="Pitch angle (deg)")
        legend(axes)
        axes = panel(
            figure, 3, 2, (5, 6), xlabel="Time (s)", title="Heading angle (deg)"
        )
        axes.plot(t, angles[:, 2], label="Yaw angle (deg)")
        legend(axes)

        figure = new(2, "Vessel velocities", (9, 9))
        axes = panel(figure, 3, 1, 1, xlabel="Time (s)", title="Speed (m/s)")
        axes.plot(t, np.hypot(nu[:, 0], nu[:, 1]))
        axes = panel(
            figure, 3, 1, 2, xlabel="Time (s)", title="Linear velocities (m/s)"
        )
        for i, name in enumerate(("u", "v", "w")):
            axes.plot(t, nu[:, i], label=f"{name} (m/s)")
        legend(axes)
        axes = panel(
            figure,
            3,
            1,
            3,
            xlabel="Time (s)",
            title="Angular velocities (deg/s)",
        )
        for i, name in enumerate(("p", "q", "r")):
            axes.plot(t, np.rad2deg(nu[:, 3 + i]), label=f"{name} (deg/s)")
        legend(axes)

        for number, field, name, title in (
            (
                3,
                "tau",
                "Control forces and moments",
                "Generalized control forces",
            ),
            (
                4,
                "tau_wave1",
                "First-order wave loads",
                "Generalized 1st-order wave-induced forces for\n"
                + sea_state(environment),
            ),
            (
                5,
                "tau_wave2",
                "Mean wave-drift loads",
                "Generalized 2nd-order mean wave-drift loads for\n"
                + sea_state(environment),
            ),
        ):
            figure = new(number, name, (10, 12))
            figure.suptitle(title)
            stack(figure, t, data[field].T, _DOF, legends=True)

        figure = new(6, "Wave spectrum and elevation", (10, 8))
        wave_spectrum(panel(figure, 2, 1, 1), environment)
        axes = panel(
            figure,
            2,
            1,
            2,
            xlabel="Time (s)",
            ylabel="m",
            title=f"Wave elevation for wave direction {sea_state(environment)}",
        )
        axes.plot(t, data["waveElevation"], color=BLUE)
    return new.figures


def runCase(
    vessel: Mapping, cfg: Mapping, plotFigures: Mapping | None = None
) -> dict[int, Figure]:
    """What the setup window does when asked to run, as ``SIMhydroVessel.m``.

    Simulate, replace the figures ``plotFigures`` of the last run by new ones,
    then print the modal properties and the data of the vessel.
    """
    print(f"Vessel MAT-file: {vessel['matFile']}")
    print(f"Hydrodynamic reference: {hydrodynamicReference(vessel)[0]}")
    data = SIMhydroVessel(cfg)
    if plotFigures:
        import matplotlib.pyplot as plt

        for figure in plotFigures.values():
            plt.close(figure)
    plotFigures = plotSIMhydroVessel(data)
    model = data["vessel"]
    print(_modal_table(model))
    displayHydroData(model)
    return plotFigures


def _modal_table(vessel: Mapping) -> str:
    """What ``modalFromMDG(M, D, G, 1)`` prints in MATLAB."""
    values = modalFromMDG(vessel["M"], vessel["D"], vessel["G"])
    T1, T2, T6, w3, w4, w5, zeta3, zeta4, zeta5, T3 = values
    submerged = np.isnan(w3)
    rule = "-" * 66
    lines = ["", rule, "MODAL PROPERTIES OF THE VESSEL MODEL", rule]
    lines.append("Aperiodic mode      Time constant [s]")
    lines += [f"Surge, T1                 {T1:10.4f}"]
    lines += [f"Sway,  T2                 {T2:10.4f}"]
    if submerged:
        lines.append(f"Heave, T3                 {T3:10.4f}")
    lines.append(f"Yaw,   T6                 {T6:10.4f}")
    lines += ["", "Oscillatory mode    Frequency [rad/s]    Damping ratio [-]"]
    if not submerged:
        lines.append(f"Heave, w3                 {w3:10.4f}            {zeta3:10.4f}")
    lines.append(f"Roll,  w4                 {w4:10.4f}            {zeta4:10.4f}")
    lines.append(f"Pitch, w5                 {w5:10.4f}            {zeta5:10.4f}")
    return "\n".join(lines) + "\n"


# What the command line calls, to take the name of a vessel
PROGRAMS = {"SIMhydroVessel": _from_vessel_file}


if __name__ == "__main__":
    raise SystemExit(run_module(__name__))
