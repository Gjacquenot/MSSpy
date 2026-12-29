"""Check of a vessel data file, ported from MSS ``HYDRO/checkHydroVessel.m``."""

from collections.abc import Mapping
from pathlib import Path
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike

from .maneuvering import computeManeuveringModel
from .vessels import loadVessel, resolveHydroVesselFile


class VesselCheck(NamedTuple):
    summary: list  # file name, force RAO summary and maneuvering model summary
    model: dict  # the vessel, with M, D and G where they could be obtained
    hasForceRAO: bool


def _finite(values: ArrayLike) -> bool:
    array = np.asarray(values)
    return bool(
        np.issubdtype(array.dtype, np.number)
        and np.isrealobj(array)
        and np.all(np.isfinite(array))
    )


def _increasing(values: ArrayLike, count: int) -> bool:
    values = np.atleast_1d(np.asarray(values))
    return (
        _finite(values)
        and values.ndim == 1
        and values.size >= count
        and values[0] >= 0
        and bool(np.all(np.diff(values) > 0))
    )


def _matrix6(values: ArrayLike) -> bool:
    return _finite(values) and np.shape(values) == (6, 6)


def _table(values: ArrayLike) -> bool:
    return _finite(values) and np.shape(values)[:2] == (6, 6) and np.size(values) > 0


def _inspectForceRAOs(vessel: Mapping) -> tuple[str, bool]:
    rao = vessel.get("forceRAO")
    if rao is None or (not isinstance(rao, Mapping) and np.size(rao) == 0):
        return "Force RAOs are missing.", False
    if not (
        isinstance(rao, Mapping)
        and {"w", "amp", "phase"} <= set(rao)
        and "headings" in vessel
        and _increasing(rao["w"], 2)
        and _increasing(vessel["headings"], 1)
        and np.ravel(vessel["headings"])[-1] < 2 * np.pi
    ):
        return "Force RAO frequency or heading data are incomplete or invalid.", False
    if len(rao["amp"]) != 6 or len(rao["phase"]) != 6:
        return "Force RAOs require amplitude and phase for all six DOFs.", False

    w, headings = np.ravel(rao["w"]), np.ravel(vessel["headings"])
    for dof, (amp, phase) in enumerate(zip(rao["amp"], rao["phase"], strict=True)):
        amp, phase = np.asarray(amp), np.asarray(phase)
        if not all(
            table.ndim >= 2
            and table.shape[:2] == (w.size, headings.size)
            and _finite(table)
            for table in (amp, phase)
        ):
            return (
                f"Force RAO amplitude or phase data are invalid for DOF {dof + 1}.",
                False,
            )
    low, high = np.rad2deg(headings[[0, -1]])
    return (
        f"Force RAOs: {w[0]:.4g} to {w[-1]:.4g} rad/s, {low:.4g} to {high:.4g} deg "
        f"({headings.size} headings).",
        True,
    )


def _inspectManeuveringModel(vessel: Mapping) -> tuple[dict, str]:
    matrixNames = ("M", "D", "G")
    model = {
        key: value
        for key, value in vessel.items()
        if key not in matrixNames or _matrix6(value)
    }
    if all(name in model for name in matrixNames):
        return model, "Showing M, D and G as saved in the MAT-file."

    required = ("MRB", "A", "B", "C", "freqs")
    missing = [name for name in required if name not in vessel]
    if missing:
        return model, f"Cannot compute M, D and G. Missing {', '.join(missing)}."
    freqs = np.ravel(vessel["freqs"])
    A, B = np.asarray(vessel["A"]), np.asarray(vessel["B"])
    if not (
        _increasing(freqs, 2)
        and np.count_nonzero(freqs < 10) >= 2
        and _matrix6(vessel["MRB"])
        and all(_table(X) and X.shape[2] == freqs.size for X in (A, B))
        and _table(vessel["C"])
    ):
        return model, (
            "Cannot compute M, D and G. Invalid frequency grid or coefficient matrices."
        )

    C = np.asarray(vessel["C"], dtype=float)
    C = C.reshape(6, 6, -1)[:, :, 0]
    G345 = C[2:5, 2:5]
    powerBased = vessel.get("powerBased", {})
    if not isinstance(powerBased, Mapping):
        powerBased = {}
    if abs(G345[0, 0]) > 1e-10 * max(1, np.linalg.norm(G345)):
        dampingFields = ["T_126", "delta_zeta_345"]
        if np.size(powerBased.get("kappa_126", [])):
            dampingFields[0] = "kappa_126"
    else:
        dampingFields = ["T_1236", "delta_zeta_45"]
    missing = [n for n in dampingFields if np.size(powerBased.get(n, [])) == 0]
    if missing:
        return model, (
            f"Cannot compute M, D and G. Missing damping inputs: {', '.join(missing)}."
        )

    omega_p = powerBased.get("omega_p", 1.0)
    if np.size(omega_p) == 0:
        omega_p = 1.0
    if not (_finite(omega_p) and np.size(omega_p) == 1 and omega_p > 0):
        return model, (
            "Cannot compute M, D and G. The saved PM frequency parameter is invalid."
        )
    omega_p = float(omega_p)
    try:
        equivalent = computeManeuveringModel(vessel, omega_p)
        if not all(_matrix6(equivalent[n]) for n in ("M", "D", "G", "Minv")):
            raise ValueError("The computed maneuvering matrices are not finite.")
    except (ValueError, KeyError, np.linalg.LinAlgError) as problem:
        return model, (
            f"Cannot compute M, D and G at PM omega_p = {omega_p:.4g} rad/s. {problem}"
        )
    return equivalent, (
        f"Computed M, D and G in memory using PM omega_p = {omega_p:.4g} rad/s."
    )


def checkHydroVessel(matFile: str | Path) -> VesselCheck:
    """Report what a vessel data file provides.

    MATLAB prints the report and can pick the file in a dialog; here the report
    is returned.

    MATLAB documentation
    --------------------
    From ``HYDRO/checkHydroVessel.m``:

    checkHydroVessel opens a file picker for an MSS vessel MAT-file.
    checkHydroVessel(matFile) checks a specified file from the command line.

    The report summarizes the force RAO grids and saved damping inputs. It
    displays saved M, D and G or computes them in memory from the hydrodynamic
    data and saved damping inputs. The calculation uses the saved PM frequency
    parameter when present, or the MSS reference of 1.0 rad/s. The MAT-file is
    read-only. A vessel-specific simulation can use its own damping settings.

    Original author: Thor I. Fossen
    Date:   2026-12-03
    """
    path = resolveHydroVesselFile(matFile)
    vessel = loadVessel(path)
    raoSummary, hasForceRAO = _inspectForceRAOs(vessel)
    model, modelSummary = _inspectManeuveringModel(vessel)
    return VesselCheck([Path(path).name, raoSummary, modelSummary], model, hasForceRAO)
