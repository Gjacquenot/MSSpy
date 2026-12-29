"""RAO and wave-response examples of ``mssExamples``."""

from collections.abc import Sequence

import numpy as np

from .._simulation import RandomSource
from ..hydro.vessels import loadVessel
from ..library.constants import mssConstants
from ..library.wave_response import (
    spheroidRAO,
    waveForceRAO,
    waveInitialization,
    waveMotionRAO,
)


def exPlotRAO(headings: Sequence[float] = (0, 30, 60, 90, 120, 150, 180)) -> dict:
    """The motion and force RAOs of the Otter that MATLAB plots.

    ``headings`` are in degrees, as in ``plotRAO``. The amplitudes and unwrapped
    phases have the shape (6, frequencies, headings).
    """
    vessel = loadVessel("otter_80kg.mat")
    available = np.rad2deg(np.ravel(vessel["headings"]))
    columns = []
    for heading in headings:
        distance = np.abs(np.mod(available - heading + 180, 360) - 180)
        if distance.min() > 1e-6:
            raise ValueError(f"Heading {heading} deg is not in vessel['headings']")
        columns.append(int(np.argmin(distance)))

    out = {"headings": np.deg2rad(headings)}
    for kind in ("motionRAO", "forceRAO"):
        rao = vessel[kind]
        amp, phase = [], []
        for dof in range(6):
            values = [np.asarray(rao[key][dof]) for key in ("amp", "phase")]
            values = [v[:, :, 0] if v.ndim == 3 else v for v in values]
            amp.append(values[0][:, columns])
            phase.append(np.unwrap(values[1], axis=0)[:, columns])
        out[kind] = {
            "w": np.ravel(rao["w"]),
            "amp": np.array(amp),
            "phase": np.array(phase),
        }
    return out


def _environment(
    Hs: float, w0: float, spectrumType: str, spreadingFlag: bool, numFreqIntervals: int
) -> dict:
    return {
        "Hs": Hs,
        "w0": w0,
        "spectrumType": spectrumType,
        "spreadingFlag": spreadingFlag,
        "numFreqIntervals": numFreqIntervals,
        "numDirections": 24,
    }


def exWaveForceRAO(
    matFile: str = "supply.mat",
    spectrumType: str = "JONSWAP",
    spreadingFlag: bool = False,
    Hs: float = 3,
    w0: float = 0.8,
    beta_wave: float = np.deg2rad(140),
    T_final: float = 100,
    *,
    rng: RandomSource | None = None,
) -> dict:
    """Time series of the 1st-order wave loads on a ship at 5 m/s.

    The keywords are the choices of the MATLAB dialog. ``matFile`` may be
    "AUV_FUNCTION" for the RAOs of a submerged spheroid.
    """
    rng = np.random.default_rng(1) if rng is None else rng
    if matFile == "AUV_FUNCTION":
        vessel = {"main": {"g": mssConstants().g}}
        vessel = spheroidRAO(vessel, 1.2, 0.3, 5.0, True)
    else:
        vessel = loadVessel(matFile)
    environment = _environment(Hs, w0, spectrumType, spreadingFlag, 100)
    environment, waveModel = waveInitialization(vessel, environment, rng=rng)

    h, update_period = 0.02, 0.1
    t = h * np.arange(int(np.floor(T_final / h + 1e-9)) + 1)
    tau_wave1, waveElevation = np.zeros((t.size, 6)), np.zeros(t.size)
    next_time = 0.0
    for i, time in enumerate(t):
        U = 5.0
        psi = np.deg2rad(np.sin(0.1 * time))
        if time >= next_time:
            tau, elevation, waveModel = waveForceRAO(time, waveModel, U, psi, beta_wave)
            next_time += update_period
        tau_wave1[i], waveElevation[i] = tau, elevation
    return {
        "t": t,
        "tau_wave1": tau_wave1,
        "waveElevation": waveElevation,
        "S_M": environment["S_M"],
        "Omega": environment["Omega"],
        "mu": environment["mu"],
        "spectrumType": spectrumType,
        "spreadingFlag": spreadingFlag,
        "Hs": Hs,
        "w0": w0,
        "beta_wave": beta_wave,
    }


def exWaveMotionRAO(
    matFile: str = "supply.mat",
    spectrumType: str = "Modified PM",
    spreadingFlag: bool = False,
    Hs: float = 10,
    Tz: float = 10,
    beta_wave: float = np.deg2rad(140),
    T_final: float = 200,
    *,
    rng: RandomSource | None = None,
) -> dict:
    """Time series of the wave-frequency motions of a ship at 5 m/s."""
    rng = np.random.default_rng(1) if rng is None else rng
    vessel = loadVessel(matFile)
    w0 = 2 * np.pi / (Tz / 0.710)  # peak frequency from the zero-crossing period
    environment = _environment(Hs, w0, spectrumType, spreadingFlag, 60)
    environment, waveModel = waveInitialization(vessel, environment, "motion", rng=rng)

    h, update_period = 0.02, 0.1
    t = h * np.arange(int(np.floor(T_final / h + 1e-9)) + 1)
    eta_WF, nu_WF = np.zeros((t.size, 6)), np.zeros((t.size, 6))
    nudot_WF, waveElevation = np.zeros((t.size, 6)), np.zeros(t.size)
    next_time = 0.0
    for i, time in enumerate(t):
        U = 5.0
        psi = np.deg2rad(np.sin(0.1 * time))
        if time >= next_time:
            eta, nu, nudot, elevation, waveModel = waveMotionRAO(
                time, waveModel, U, psi, beta_wave
            )
            next_time += update_period
        eta_WF[i], nu_WF[i], nudot_WF[i] = eta, nu, nudot
        waveElevation[i] = elevation
    return {
        "t": t,
        "eta_WF": eta_WF,
        "nu_WF": nu_WF,
        "nudot_WF": nudot_WF,
        "waveElevation": waveElevation,
        "S_M": environment["S_M"],
        "Omega": environment["Omega"],
        "mu": environment["mu"],
        "spectrumType": spectrumType,
        "spreadingFlag": spreadingFlag,
        "Hs": Hs,
        "w0": w0,
        "beta_wave": beta_wave,
    }
