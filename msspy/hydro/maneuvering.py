"""Maneuvering model from frequency-dependent hydrodynamic data (MSS ``HYDRO``)."""

import warnings
from collections.abc import Mapping

import numpy as np
from numpy.typing import ArrayLike
from scipy.integrate import trapezoid
from scipy.interpolate import PchipInterpolator

from ..library.constants import mssConstants
from ..library.numerical_methods import invQR


def _given(data: Mapping, key: str) -> bool:
    return key in data and np.size(data[key]) > 0


def computeManeuveringModel(
    vessel: Mapping,
    omega_p: float = 1.0,
    aperiodicDamping: ArrayLike | None = None,
    delta_zeta: ArrayLike | None = None,
) -> dict:
    """Return a copy of ``vessel`` with equivalent added mass and damping.

    The frequency-dependent A and B are averaged over a Pierson-Moskowitz
    spectrum with peak frequency ``omega_p``. A floating vessel takes time
    constants ``T_126`` and damping ratio increments ``delta_zeta_345``, a
    submerged one ``T_1236`` and ``delta_zeta_45``. Parameters that are not
    given are read from ``vessel["powerBased"]``. Where MATLAB would prompt for
    one, the upstream default is used; ``T_126`` has none.
    """
    if not (np.isfinite(omega_p) and omega_p > 0):
        raise ValueError("omega_p must be a positive number")
    vessel = dict(vessel)
    powerBased = dict(vessel.get("powerBased", {}))

    C = np.asarray(vessel["C"], dtype=float)
    restoring = C[:, :, 0] if C.ndim == 3 else C
    G = np.zeros((6, 6))
    G[2:5, 2:5] = restoring[2:5, 2:5]
    heaveIsRestored = abs(G[2, 2]) > 1e-10 * max(1, np.linalg.norm(G))

    legacy = False  # old data files with damping percentages kappa_126
    if aperiodicDamping is None:
        if heaveIsRestored and _given(powerBased, "kappa_126"):
            aperiodicDamping = powerBased["kappa_126"]
            legacy = True
            warnings.warn(
                "Reusing the saved kappa_126 percentages; explicit inputs are "
                "time constants T_126",
                stacklevel=2,
            )
        elif heaveIsRestored and _given(powerBased, "T_126"):
            aperiodicDamping = powerBased["T_126"]
        elif not heaveIsRestored:
            aperiodicDamping = powerBased.get("T_1236", [])
            if np.size(aperiodicDamping) == 0:
                aperiodicDamping = [50, 5, 5, 5]
        else:
            raise ValueError("A floating vessel needs the time constants T_126")
    if delta_zeta is None:
        key = "delta_zeta_345" if heaveIsRestored else "delta_zeta_45"
        default = [0, 0.1, 0] if heaveIsRestored else [0.2, 0.2]
        delta_zeta = powerBased[key] if _given(powerBased, key) else default

    T = np.asarray(aperiodicDamping, dtype=float).ravel()
    zeta = np.asarray(delta_zeta, dtype=float).ravel()
    surface = T.size == 3 and zeta.size == 3
    if not surface and not (T.size == 4 and zeta.size == 2):
        raise ValueError(
            "Use T_126 and delta_zeta_345 (3+3 values) for a floating vessel or "
            "T_1236 and delta_zeta_45 (4+2 values) for a submerged one"
        )
    if surface != heaveIsRestored:
        raise ValueError("The damping parameters do not match the heave stiffness")
    if not np.all(np.isfinite(T)) or np.any(T < 0) or (not legacy and np.any(T == 0)):
        raise ValueError("The time constants must be finite and positive")
    if not np.all(np.isfinite(zeta) & (zeta >= 0)):
        raise ValueError("The damping ratio increments must be nonnegative")

    # Spectrum-weighted added mass and potential damping
    freqs = np.asarray(vessel["freqs"], dtype=float).ravel()
    keep = freqs < 10
    freqs = freqs[keep]
    omega_min = freqs.min() or 1e-6
    fine = np.linspace(omega_min, freqs.max(), 1000)
    S = 8.1e-3 * mssConstants().g ** 2 / fine**5 * np.exp(-0.74 * (omega_p / fine) ** 4)
    m_0 = trapezoid(S, fine)
    if not (np.isfinite(m_0) and m_0 > 0):
        raise ValueError("The wave-spectrum weight is zero on this frequency grid")
    A_eq, B_eq = (
        trapezoid(
            PchipInterpolator(freqs, np.asarray(vessel[name])[:, :, keep], axis=2)(fine)
            * (S / m_0),
            fine,
        )
        for name in ("A", "B")
    )

    M = np.asarray(vessel["MRB"], dtype=float) + A_eq
    Bv = np.zeros((6, 6))
    time_constant_dofs = [0, 1, 5] if surface else [0, 1, 2, 5]
    restored_dofs = [2, 3, 4] if surface else [3, 4]
    for value, i in zip(T, time_constant_dofs, strict=True):
        if legacy:
            Bv[i, i] = value * B_eq[i, i]
            continue
        target = M[i, i] / value
        viscous = target - B_eq[i, i]
        if viscous < -1e-10 * max(1, abs(target), abs(B_eq[i, i])):
            raise ValueError(
                f"T_{i + 1} = {value:.4g} s requires negative viscous damping; "
                f"choose at most {M[i, i] / B_eq[i, i]:.4g} s"
            )
        Bv[i, i] = max(0, viscous)
    for value, i in zip(zeta, restored_dofs, strict=True):
        Bv[i, i] = 2 * value * np.sqrt(M[i, i] * G[i, i])
    D = B_eq + Bv

    powerBased.update(
        omega_p=omega_p,
        spectrumType="PM",
        gamma=np.empty(0),
        A_eq=A_eq,
        B_eq=B_eq,
        Bv=Bv,
    )
    if surface:
        if legacy:
            powerBased["kappa_126"] = T
        else:
            powerBased.pop("kappa_126", None)
        powerBased["delta_zeta_345"] = zeta
    else:
        powerBased["T_1236"] = T
        powerBased["delta_zeta_45"] = zeta
    powerBased["T_126"] = np.array([M[i, i] / D[i, i] for i in (0, 1, 5)])
    vessel.update(powerBased=powerBased, MA=A_eq, M=M, Minv=invQR(M), G=G, D=D)
    return vessel
