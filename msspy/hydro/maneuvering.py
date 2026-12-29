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

    MATLAB documentation
    --------------------
    From ``HYDRO/computeManeuveringModel.m``:

    Computes the power-based equivalent added mass A_eq and potential damping B_eq
    by integrating the frequency-dependent hydrodynamic matrices A_U(omega) and
    B_U(omega) using the wave spectrum S(omega) as a weighting function. The
    diagonal viscous damping matrix Bv is computed using one of two call patterns:

      Floating vessel:   T_126            (3 elements) and
                         delta_zeta_345   (3 elements)
      Submerged vehicle: T_1236           (4 elements) and
                         delta_zeta_45    (2 elements)

    Floating-vessel formulation:
      T_126 = [T_1 T_2 T_6] contains positive total velocity-decay time
      constants [s] for the unrestrained surge, sway and yaw modes:

          Bv(i,i) = M(i,i) / T_i - B_eq(i,i), i = 1, 2, 6.

      The requested T_i must not require negative additional viscous damping.
      These are diagonal, uncoupled targets; coupled decay times can differ.
      The vector
      delta_zeta_345 = [delta_zeta_3 delta_zeta_4 delta_zeta_5] specifies
      increments in the heave, roll and pitch damping ratios:

          Bv(i,i) = 2 * delta_zeta_i * sqrt(M(i,i) * G(i,i)), i = 3, 4, 5.

    Submerged-vehicle formulation:
      T_1236 = [T_1 T_2 T_3 T_6] specifies positive target time constants
      [s] for the unrestrained surge, sway, heave and yaw modes. For the
      uncoupled scalar model M(i,i)*nu_dot_i + D(i,i)*nu_i = 0,

          T_i = M(i,i) / D(i,i),
          Bv(i,i) = M(i,i) / T_i - B_eq(i,i),  i = 1, 2, 3, 6.

      Thus, smaller T_i gives greater damping. The requested T_i must not
      require negative Bv(i,i). In a coupled model, the modal time constants
      can differ slightly from these diagonal, uncoupled target values. The
      vector delta_zeta_45 = [delta_zeta_4 delta_zeta_5] specifies damping-
      ratio increments for the restored roll and pitch modes using the same
      formula as above.

    The vector dimensions select the formulation (3+3 or 4+2 parameters).
    The selection is then checked using the heave restoring coefficient
    G(3,3). For a surface-piercing floating vessel, a vertical displacement
    changes the displaced volume through the waterplane area and produces a
    linear hydrostatic heave restoring force; consequently, G(3,3) is nonzero.
    For a freely submerged, constant-volume vehicle in homogeneous water, a
    small vertical displacement changes neither weight nor buoyancy, so there
    is no linear hydrostatic heave stiffness and G(3,3) = 0. Heave is therefore
    an aperiodic mode and requires T_3. Numerically, G(3,3) is treated as zero
    when abs(G(3,3)) <= 1e-10 * max(1,norm(G,'fro')).
    This classification assumes no tether, vertical spring, or modeled
    depth-dependent buoyancy that would give a submerged vehicle heave stiffness.

    The total effective damping matrix is D = B_eq + Bv. The corresponding system
    inertia matrix is M = MRB + MA where MA = A_eq.

    The equivalent matrices are computed as:

      A_eq = ∫ A_U(ω) S_N(ω) dω
      B_eq = ∫ B_U(ω) S_N(ω) dω

    where

      S(ω)                 : Wave energy spectrum
      S_N(ω) = S(ω) / m_0  : Normalized wave spectrum
      m_0 = ∫ S(ω) dω      : Zero spectral moment
      A_U(ω) and B_U(ω)    : Added mass and damping matrices at speed U
      S uses the Pierson-Moskowitz spectrum in Fossen (2025), Eq. (7).

    The integrals are evaluated numerically using trapezoidal integration.
    This ensures that the kinetic energy and power dissipation properties
    of the frequency-dependent system are preserved in the equivalent
    constant matrices.

    Inputs:
      vessel         - Structure containing vessel hydrodynamic data
      omega_p        - Frequency parameter in Fossen (2025), Eq. (7),
                       in rad/s (default 1.0). The spectral peak is
                       (4*0.74/5)^(1/4) times this parameter.
      aperiodicDamping - Floating vessel: T_126, positive target time constants
                        [s] for DOFs 1, 2 and 6. There is no universal default;
                        choose values feasible for the equivalent model.
                        Submerged vehicle: T_1236, the target time constants
                        [s] for DOFs 1, 2, 3 and 6. The default is
                        [50 5 5 5] s.
      delta_zeta       - Floating vessel: damping-ratio increments
                         delta_zeta_345 for DOFs 3, 4 and 5. The default is
                         [0 0.1 0].
                         Submerged vehicle: damping-ratio increments
                         delta_zeta_45 for DOFs 4 and 5. The default is [0.2 0.2].
      plotFlag       - Set to 1 to plot A(omega) and B(omega), 0 otherwise

    Outputs:
      vessel.powerBased.omega_p - PM frequency parameter used for weighting
      vessel.powerBased.A_eq    - 6x6 equivalent added mass matrix
      vessel.powerBased.B_eq    - 6x6 equivalent damping matrix
      vessel.powerBased.Bv      - 6x6 viscous damping matrix

    Usage:
      load <vessel>;  % supply, s175, tanker, fpso, semisub, testShip, LAUV_marie

      Omitted or empty omega_p uses the fixed 1.0 rad/s reference. If damping
      inputs have not previously been stored in vessel.powerBased, you will be
      asked to supply the viscous damping parameters:

        vessel = computeManeuveringModel(vessel);
        vessel = computeManeuveringModel(vessel, omega_p);
        vessel = computeManeuveringModel(vessel, omega_p, [], [], 1); % Plotting

      Supply all model inputs explicitly (no prompts are displayed):

        vessel = computeManeuveringModel(vessel, omega_p, T_126, delta_zeta_345);
        vessel = computeManeuveringModel(vessel, omega_p, T_1236, delta_zeta_45);
        vessel = computeManeuveringModel(vessel, 0.8, [50 5 5 5], [0.2 0.2]);

      Supply all model inputs explicitly and enable plotting.

        vessel = computeManeuveringModel(vessel, omega_p, T_126, delta_zeta_345, 1);

      Legacy saved powerBased.kappa_126 inputs are reused with a warning when
      aperiodicDamping is omitted, preserving Bv(i,i) = kappa_i * B_eq(i,i).
      They take precedence over T_126 because old processed files also store
      derived time constants. Explicit three-element inputs always mean seconds;
      old percentage vectors passed explicitly must be migrated by the caller.

    Display the matrices:

        display(vessel.powerBased.A_eq, 'A_eq')
        display(vessel.powerBased.B_eq, 'B_eq')
        display(vessel.powerBased.Bv, 'Bv')

    Reference:
        Fossen, T. I. (2025). Maneuvering Coefficient Estimation from Frequency-
        Dependent Added Mass and Damping: A Power-Based Approach.
        Ocean Engineering, 341, 122494.

    Original author: Thor I. Fossen
    Date: 2025-03-10
    Revisions:
      2026-04-07 Use only potential damping vessel.B when computing B_eq.
      2026-09-27 Introduced the structure vessel.powerBased and added
         formulas for the viscous damping matrix Bv. Prompt for damping increments
         when they are not supplied.
      2026-10-04 Added the submerged-vehicle formulation using T_1236 and
         delta_zeta_45. The G(3,3) restoring coefficient validates the call.
      2026-10-24 Use T_126 for floating vessels; retain saved kappa_126 inputs
         with a warning for backward compatibility.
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
