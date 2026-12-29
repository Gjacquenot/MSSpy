"""Default settings of the hydrodynamic vessel simulation, ``hydroVesselConfig``."""

from pathlib import Path

import numpy as np

from .vessels import loadVessel

# What each vessel changes to the generic defaults
_HEADING = {"wn": 1.0, "zeta": 1.0}
_FAST_DP = [0.3, 0.3, 0.9]
_AT_10_M = [10, 10, 0, np.deg2rad(5), 0, 0]
_PRESETS = {
    "supply.mat": {
        "T_final": 600,
        "h": 0.05,
        "eta": _AT_10_M,
        "mode": "DPsystem",
        "dp_wn": _FAST_DP,
        "heading": _HEADING | {"tauX": 180e3},
    },
    "s175.mat": {
        "T_final": 600,
        "h": 0.05,
        "eta": _AT_10_M,
        "dp_wn": _FAST_DP,
        "heading": _HEADING | {"tauX": 120e3},
    },
    "tanker.mat": {"T_final": 600, "h": 0.05, "heading": _HEADING | {"tauX": 120e3}},
    "semisub.mat": {
        "T_final": 500,
        "h": 0.05,
        "mode": "DPsystem",
        "heading": _HEADING | {"tauX": 120e3},
    },
    "fpso.mat": {"T_final": 600, "h": 0.05, "heading": _HEADING | {"tauX": 120e3}},
    "testship.mat": {
        "eta": _AT_10_M,
        "dp_wn": _FAST_DP,
        "heading": _HEADING | {"tauX": 10e3},
    },
    "lauv_marie.mat": {
        "Hs": 0.5,
        "w0": 2.0,
        "eta": [0, 0, 5, 0, 0, 0],
        "dp_wn": [0.5, 0.5, 1.5],
        "heading": {"tauX": 20, "wn": 1.5, "zeta": 1.0},
    },
}


def _stored_damping(vessel: dict, matFile: str) -> dict:
    """Return the damping inputs saved in ``vessel["powerBased"]``."""
    powerBased = vessel.get("powerBased")
    if powerBased is None:
        raise ValueError(f"{matFile} does not contain power-based damping inputs")
    for keys in (("T_1236", "delta_zeta_45"), ("T_126", "delta_zeta_345")):
        if all(key in powerBased for key in keys):
            damping = {key: powerBased[key] for key in keys}
            break
    else:
        raise ValueError(f"{matFile} has incomplete power-based damping inputs")
    nonlinear = np.asarray(powerBased.get("nonlinear_456", [0, 0, 0]), dtype=float)
    if nonlinear.size != 3 or not np.all(np.isfinite(nonlinear) & (nonlinear >= 0)):
        raise ValueError("nonlinear_456 must contain three nonnegative multipliers")
    damping["nonlinear_456"] = nonlinear.ravel()
    return damping


def hydroVesselConfig(matFile: str | Path, useGenericDefaults: bool = False) -> dict:
    """Return the configuration used by ``SIMhydroVessel`` for ``matFile``.

    It holds the simulation, environment, controller and damping settings. Set
    ``useGenericDefaults`` for a vessel file without a preset. Edit the returned
    dictionary to change a setting.

    MATLAB documentation
    --------------------
    From ``HYDRO/utils/hydroVesselConfig.m``:

    cfg = hydroVesselConfig(matFile,useGenericDefaults) returns default
    simulation, environment, controller, and damping parameters for the file
    matFile. Common defaults are defined first and vessel-specific values are
    applied afterwards. Damping inputs are loaded from vessel.powerBased in
    the MAT-file for both Capytaine and WAMIT vessels.

    Input:
      matFile: Vessel data filename, for example 'supply.mat'
      useGenericDefaults: Optional logical flag for a custom MAT-file. When
                         true, generic defaults are used instead
                         of a named vessel preset.

    Output:
      cfg: Configuration structure used by SIMhydroVessel

    Original author: Thor I. Fossen
    Date:      2026-10-04
    Revisions:
      2026-10-04 Made heading autopilot the default except for the supply
                 vessel and semisubmersible, which use DP control.
      2026-10-05 Use vessel.powerBased as the default source for Capytaine
                 linear damping inputs; retain commented per-vessel overrides.
      2026-10-07 Added generic editable defaults for custom vessel MAT-files.
      2026-10-09 Use initial JONSWAP parameters within the recommended range.
      2026-10-28 Read JSON-backed damping, including nonlinear multipliers,
                 from the MAT-file for both Capytaine and WAMIT vessels.
    """
    if useGenericDefaults not in (0, 1):
        raise ValueError("useGenericDefaults must be a logical scalar")
    cfg = {
        "vessel": {"matFile": str(matFile)},
        "RAO_update_period": 0.1,
        "environment": {
            "Vc": 0.5,
            "betaVc": np.deg2rad(30),
            "Hs": 2.0,
            "w0": 1.0,
            "beta_wave": np.deg2rad(140),
            "spectrumType": "JONSWAP",
            "spreadingFlag": True,
            "numFreqIntervals": 100,
            "numDirections": 24,
        },
        "simulation": {"T_final": 180, "h": 0.02},
        "initial": {"nu": np.zeros(6), "eta": np.zeros(6)},
        "control": {
            "mode": "headingAutopilot",
            "setpointChangeTime": 50,
            "dp": {
                "eta_ref": np.zeros(3),
                "eta_ref_after": np.array([0, 0, np.deg2rad(40)]),
                "wn": np.array([0.1, 0.1, 0.3]),
                "zeta": np.ones(3),
                "T_f": 30,
            },
            "heading": {
                "psi_ref": 0.0,
                "psi_ref_after": np.deg2rad(30),
                "r_max": np.deg2rad(2.0),
                "wn": 1.0,
                "zeta": 1.0,
                "tauX": 0,
            },
        },
    }
    if not useGenericDefaults:
        preset = _PRESETS.get(Path(matFile).name.lower())
        if preset is None:
            raise ValueError(f"Unsupported hydrodynamic model: {matFile}")
        for key in ("T_final", "h"):
            cfg["simulation"][key] = preset.get(key, cfg["simulation"][key])
        for key in ("Hs", "w0"):
            cfg["environment"][key] = preset.get(key, cfg["environment"][key])
        if "eta" in preset:
            cfg["initial"]["eta"] = np.array(preset["eta"], dtype=float)
        cfg["control"]["mode"] = preset.get("mode", cfg["control"]["mode"])
        if "dp_wn" in preset:
            cfg["control"]["dp"]["wn"] = np.array(preset["dp_wn"])
        cfg["control"]["heading"].update(preset["heading"])

    vessel = loadVessel(matFile)
    cfg["damping"] = _stored_damping(vessel, str(matFile))
    if useGenericDefaults:  # start a submerged vehicle at its operating depth
        main = vessel.get("main", {})
        depth = main.get("submergenceDepth", np.nan)
        if main.get("submerged") and np.ndim(depth) == 0 and np.isfinite(depth):
            cfg["initial"]["eta"][2] = depth
    return cfg
