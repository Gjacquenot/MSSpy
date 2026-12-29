"""Wave loads and motions from RAO data, ported from MSS ``LIBRARY/environment``.

``vessel`` and ``environment`` are dictionaries with the field names of the
MATLAB structures, as returned by ``scipy.io.loadmat(..., simplify_cells=True)``.
MATLAB passes structures by value, so ``waveModel`` is never changed in place:
keep the model returned by each call.
"""

import warnings
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .._simulation import UniformSource
from .constants import mssConstants
from .wave_spectra import waveDirectionalSpectrum, waveSpectrum

Array = NDArray[np.float64]


@dataclass
class WaveModel:
    """Realization of a sea state for one vessel; see ``waveInitialization``.

    Arrays with two dimensions are (frequencies, directions).
    """

    raoType: str
    S_M: Array
    Amp: Array
    Omega: Array
    mu: Array
    g: float
    randomPhases: Array
    componentPhase: Array
    raoAngles: Array
    RAO_re: list  # per DOF: (frequencies, headings + 1)
    RAO_im: list
    raoReferenceDepth: float = 0.0
    encounterRate: Array | None = None
    phaseTime: float | None = None
    hasDriftRAO: bool = False
    driftCoeff: list | None = None
    driftReference: object = None
    driftAxes: object = None


def waveEncounterPhase(
    t: float, waveModel: WaveModel, Omega_e: ArrayLike
) -> tuple[Array, WaveModel]:
    """Accumulate the encounter phase up to time ``t`` (trapezoidal rule).

    MATLAB documentation
    --------------------
    From ``LIBRARY/environment/waveEncounterPhase.m``:

    waveEncounterPhase accumulates signed encounter phase (Fossen 2027, Ch. 10).
    Omega_e is the signed encounter rate for each frequency-direction pair:
      Omega_e = Omega - (Omega.^2/g)*U*cos(beta_wave - psi + mu).
    The nonnegative encounter-frequency magnitude is abs(Omega_e), but phase
    is advanced using the signed rate, including overtaking in following seas.

    Return waveModel to the next RAO call to preserve the phase history.
    Successive rates are integrated by the trapezoidal rule. On the first
    call, the current rate is assumed constant from time zero to t. Calling
    again at the same time does not advance phase. To restart a realization,
    obtain a new waveModel from waveInitialization; no persistent state is used.

    Original author: Thor I. Fossen
    Date:   2026-10-26
    """
    if not (np.isfinite(t) and t >= 0):
        raise ValueError("Time must be a finite, nonnegative scalar")
    Omega_e = np.asarray(Omega_e, dtype=float)
    if waveModel.phaseTime is None:
        phase = waveModel.randomPhases + t * Omega_e
    else:
        dt = t - waveModel.phaseTime
        if dt < 0:
            raise ValueError("Time must not decrease; reinitialize the wave model")
        phase = waveModel.componentPhase + (dt / 2) * (
            waveModel.encounterRate + Omega_e
        )
    updated = replace(
        waveModel, componentPhase=phase, encounterRate=Omega_e, phaseTime=t
    )
    return phase, updated


def _at_headings(table: Array, angles: Array, headings: Array) -> Array:
    """Interpolate each frequency row of ``table`` at the headings (NaN outside)."""
    left = np.searchsorted(angles, headings, side="right") - 1
    left = np.clip(left, 0, angles.size - 2)
    offset = headings - angles[left]
    slope = (table[:, left + 1] - table[:, left]) / (angles[left + 1] - angles[left])
    inside = (headings >= angles[0]) & (headings <= angles[-1])
    return np.where(inside, slope * offset + table[:, left], np.nan)


def _relative_headings(waveModel: WaveModel, psi: float, beta_wave: float) -> Array:
    return np.mod(beta_wave - psi + waveModel.mu, 2 * np.pi)


def _encounter_rate(waveModel: WaveModel, U: float, headings: Array) -> Array:
    Omega = waveModel.Omega[:, None]
    return Omega - (Omega**2 / waveModel.g) * U * np.cos(headings)[None, :]


def _attenuation(waveModel: WaveModel, depth: float | None, order: int) -> Array:
    """Decay of the wave loads below the depth where the RAOs were computed."""
    if depth is None:
        return np.ones((waveModel.Omega.size, 1))
    if not np.isfinite(depth):
        raise ValueError("depth must be a finite scalar in metres, positive down")
    increment = max(depth - waveModel.raoReferenceDepth, 0)
    wave_number = waveModel.Omega[:, None] ** 2 / waveModel.g
    return np.exp(-order * wave_number * increment)


def waveForceRAO(
    t: float,
    waveModel: WaveModel,
    U: float,
    psi: float,
    beta_wave: float,
    depth: float | None = None,
) -> tuple[Array, float, WaveModel]:
    """Return ``(tau_wave1, waveElevation, waveModel)``: 1st-order wave loads.

    MATLAB documentation
    --------------------
    From ``LIBRARY/environment/waveForceRAO.m``:

    waveForceRAO computes the wave elevation and the 6-DOF generalized 1st-
    order wave forces, tau_wave1, on a ship using different wave spectra
    (Modified Pierson-Moskowitz, JONSWAP, Torsethaugen) and Response
    Amplitude Operators (RAOs) (Fossen 2027, Chapters 10.2.1 and 10.2.4).
    The real and imaginary parts of the RAO tables are interpolated in
    frequency and varying relative directions to compute the RAO amplitudes
    and phases. This approach avoids unwrapping problems and interpolation
    issues in RAO phase angles.
    During maneuvering, the signed encounter rate is integrated to obtain
    phase instead of multiplying its instantaneous value by elapsed time.
    This implements the phase-accumulation convention in Chapter 10.

    INPUTS:
      t          - Time (s)
      waveModel  - Wave model returned by waveInitialization
      U          - Forward speed used in the encounter relation (m/s)
      psi        - Vessel heading angle (rad)
      beta_wave  - Wave propagation direction in NED (rad). Relative direction
                   beta_wave - psi is 0 in following seas, pi in head seas.
      depth      - Optional submerged-body depth, positive down (m). When
                   supplied, force components are attenuated below the RAO
                   reference depth using the deep-water factor exp(-k*Delta_d).
                   Omit this input for the original surface-vessel behavior.

    OUTPUTS:
      tau_wave1        - 6x1 generalized 1st-order wave forces (6-DOF)
      waveElevation    - Wave elevation (m)
      waveModel        - Updated encounter-phase history. Pass this output to
                         the next call in time, e.g.:
        [tau_wave1, waveElevation, waveModel] = waveForceRAO( ...
            t, waveModel, U, psi, beta_wave);

    Capturing waveModel is required for phase accumulation when the operating
    conditions change. A fresh initialized model evaluated at an arbitrary t
    gives the constant-speed/heading realization from time zero to t.

    Reference:
      Fossen, T. I. (2027). Handbook of Marine Craft Hydrodynamics and Motion
      Control, 3rd ed., John Wiley & Sons Ltd., Chichester, UK.

    Original author: Thor I. Fossen
    Date:      2024-07-15
    Revisions:
      2026-10-03: Added periodic RAO interpolation at 0/2*pi radians.
      2026-10-03: Use the caller-controlled random-number stream.
      2026-10-03: Replaced persistent state with an explicit waveModel.
      2026-10-14: Vectorized directional RAO interpolation and force synthesis.
                  Added optional depth attenuation for submerged vessels.
      2026-10-26: Return explicit phase history; accumulate signed encounter rate
                  with trapezoidal integration, consistent with Fossen (2027, Ch. 10).
    """
    if waveModel.raoType != "force":
        raise ValueError("waveModel must be initialized with force RAOs")
    attenuation = _attenuation(waveModel, depth, 1)
    headings = _relative_headings(waveModel, psi, beta_wave)
    Omega_e = _encounter_rate(waveModel, U, headings)
    phase, waveModel = waveEncounterPhase(t, waveModel, Omega_e)
    cos, sin = np.cos(phase), np.sin(phase)
    amplitude = waveModel.Amp
    tau = np.empty(6)
    for dof in range(6):
        re = _at_headings(waveModel.RAO_re[dof], waveModel.raoAngles, headings)
        im = _at_headings(waveModel.RAO_im[dof], waveModel.raoAngles, headings)
        tau[dof] = np.sum(attenuation * amplitude * (re * cos - im * sin))
    return tau, float(np.sum(amplitude * cos)), waveModel


def waveMotionRAO(
    t: float,
    waveModel: WaveModel,
    U: float,
    psi: float,
    beta_wave: float,
) -> tuple[Array, Array, Array, float, WaveModel]:
    """Return ``(eta_WF, nu_WF, nudot_WF, waveElevation, waveModel)``.

    MATLAB documentation
    --------------------
    From ``LIBRARY/environment/waveMotionRAO.m``:

    waveMotionRAO computes the wave elevation and the wave-frequency (WF)
    motion, eta_w, nu_w, and nu_dot_w on a ship using different wave spectra
    (Modified Pierson-Moskowitz, JONSWAP, Torsethaugen) and Response
    Amplitude Operators (RAOs) (Fossen 2027, Chapters 10.2.1 and 10.2.3).
    The total motion is:

      y_eta   = eta + eta_w
      y_nu    = nu  + nu_w
      y_nudot = nudot  + nudot_w

    where eta, nu, and nudot are the low-frequency (LF) ship model component.
    The real and imaginary parts of the RAO tables are interpolated in
    frequency and varying relative directions to compute the RAO amplitudes
    and phases. This approach avoids unwrapping problems and interpolation
    issues in RAO phase angles.
    The signed encounter rate is integrated to obtain continuous phase during
    maneuvering, consistent with Chapter 10. The velocity and acceleration
    RAOs use j*Omega_e and -Omega_e^2 at the current operating point. These
    are quasi-steady derivatives: variation of the RAO itself and of the
    encounter rate is not differentiated during a maneuver.

    INPUTS:
      t          - Time (s)
      waveModel  - Motion-RAO model returned by waveInitialization
      U          - Forward speed used in the encounter relation (m/s)
      psi        - Vessel heading angle (rad)
      beta_wave  - Wave propagation direction in NED (rad). Relative direction
                   beta_wave - psi is 0 in following seas, pi in head seas.

    OUTPUTS:
      eta_WF           - 6x1 WF position (6 DOF)
      nu_WF            - 6x1 WF velocity (m/s and rad/s)
      nudot_WF         - 6x1 WF acceleration (6 DOF)
      waveElevation    - Wave elevation (m)
      waveModel        - Updated encounter-phase history. Pass this output to
                         the next call in time, e.g.:
        [eta_WF, nu_WF, nudot_WF, waveElevation, waveModel] = waveMotionRAO( ...
            t, waveModel, U, psi, beta_wave);

    Capturing waveModel is required for phase accumulation when the operating
    conditions change. A fresh initialized model evaluated at an arbitrary t
    gives the constant-speed/heading realization from time zero to t.

    Reference:
      Fossen, T. I. (2027). Handbook of Marine Craft Hydrodynamics and Motion
      Control, 3rd ed., John Wiley & Sons Ltd., Chichester, UK.

    Original author: Thor I. Fossen
    Date:      2024-07-06
    Revisions:
      2026-10-03: Replaced persistent state with an explicit waveModel.
      2026-10-03: Added periodic RAO interpolation at 0/2*pi radians.
      2026-10-26: Return phase history and accumulate signed encounter rate;
                  use the same signed rate for velocity and acceleration RAOs.
    """
    if waveModel.raoType != "motion":
        raise ValueError("waveModel must be initialized with motion RAOs")
    headings = _relative_headings(waveModel, psi, beta_wave)
    Omega_e = _encounter_rate(waveModel, U, headings)
    phase, waveModel = waveEncounterPhase(t, waveModel, Omega_e)
    rotating = waveModel.Amp * np.exp(1j * phase)
    eta, nu, nudot = np.empty(6), np.empty(6), np.empty(6)
    for dof in range(6):
        re = _at_headings(waveModel.RAO_re[dof], waveModel.raoAngles, headings)
        im = _at_headings(waveModel.RAO_im[dof], waveModel.raoAngles, headings)
        response = (re + 1j * im) * rotating
        eta[dof] = np.sum(response.real)
        nu[dof] = np.sum((1j * Omega_e * response).real)
        nudot[dof] = np.sum((-(Omega_e**2) * response).real)
    elevation = float(np.sum(waveModel.Amp * np.cos(phase)))
    return eta, nu, nudot, elevation, waveModel


def waveDriftRAO(
    waveModel: WaveModel,
    psi: float,
    beta_wave: float,
    depth: float | None = None,
) -> tuple[Array, WaveModel]:
    """Return ``(tau_wave2, waveModel)``: mean wave drift loads in surge, sway, yaw.

    MATLAB documentation
    --------------------
    From ``LIBRARY/environment/waveDriftRAO.m``:

    waveDriftRAO computes 6-DOF generalized second-order mean wave-drift loads.
    The calculation uses the real, signed diagonal drift coefficients prepared
    by waveInitialization and the squared component amplitudes of a long- or
    short-crested irregular sea (Fossen 2027, Chapters 5 and 10):

      tau_wave2(dof) = sum H_wave2(dof,Omega,beta_RAO) .* Amp.^2

    The MSS vessel.drift layout contains coefficients for physical DOFs 1, 2,
    and 6 (surge, sway, and yaw). Consequently, this function returns zero in
    heave, roll, and pitch. It does not infer a load application point. If the
    dynamics origin differs from the hydrodynamic-data origin, transform the
    complete generalized load explicitly, for example

      tau_CO = Hmtrx(r_CO_to_data)' * tau_wave2

    Such a reference-point transformation can create roll and pitch moments
    from the horizontal drift forces. Any stored yaw coefficient is retained.

    INPUTS:
      waveModel - Force- or motion-RAO model returned by waveInitialization.
                  It must contain vessel.drift data prepared at initialization.
      psi       - Craft heading angle (rad)
      beta_wave - Wave propagation direction in NED (rad). Relative direction
                  beta_wave - psi is 0 in following seas, pi in head seas.
      depth     - Optional submerged-body depth, positive down (m). When
                  supplied, each squared-amplitude drift contribution is
                  attenuated below the RAO reference depth by exp(-2*k*Delta_d),
                  where k = Omega^2/g. Omit this input for the original
                  surface-vessel behavior.

    OUTPUTS:
      tau_wave2 - 6x1 generalized mean wave-drift load at the hydrodynamic-data
                  reference origin: [X, Y, 0, 0, 0, N]' (N, N, N, Nm, Nm, Nm)
      waveModel - Unchanged input model, returned for paired calling syntax with
                  waveForceRAO. Mean drift has no encounter-phase state.

    The coefficients are loads per squared incident-wave amplitude (N/m^2 for
    surge and sway, Nm/m^2 for yaw). Only the supplied zero-speed coefficient
    table is used. Forward speed affects neither these coefficients nor their
    heading argument; use speed-dependent drift data only after extending the
    data model explicitly. Equal-frequency mean drift is included, while
    fluctuating difference-frequency and sum-frequency QTF loads are not.

    Example:
      [environment, waveModel] = waveInitialization(vessel, environment);
      [tau_wave1, zeta, waveModel] = waveForceRAO( ...
          t, waveModel, U, psi, beta_wave);
      [tau_wave2, waveModel] = waveDriftRAO(waveModel, psi, beta_wave);

    Reference:
      Fossen, T. I. (2027). Handbook of Marine Craft Hydrodynamics and Motion
      Control, 3rd ed., John Wiley & Sons Ltd., Chichester, UK.

    Original author: Thor I. Fossen
    Date:      2026-11-14
    Revisions:
      2026-11-14: Add optional squared-amplitude depth attenuation for
                  submerged-body mean-drift loads.
    """
    if not waveModel.hasDriftRAO:
        raise ValueError("The vessel data has no mean wave-drift coefficients")
    attenuation = _attenuation(waveModel, depth, 2)
    headings = _relative_headings(waveModel, psi, beta_wave)
    tau = np.zeros(6)
    for dof, table in zip((0, 1, 5), waveModel.driftCoeff, strict=True):
        coefficient = _at_headings(table, waveModel.raoAngles, headings)
        tau[dof] = np.sum(attenuation * coefficient * waveModel.Amp**2)
    return tau, waveModel


def _spectrum_band(environment: Mapping, freqs: Array) -> tuple[Array, float]:
    """Frequency band holding 99% of the energy, limited to the RAO range."""
    Hs, w0 = environment["Hs"], environment["w0"]
    if Hs == 0:
        return np.array([freqs[0], freqs[-1]]), 1.0
    w = np.logspace(np.log10(w0 / 100), np.log10(100 * w0), 16385)
    kind = environment["spectrumType"]
    if kind == "Modified PM":
        S = waveSpectrum(5, [1, 0.710 * 2 * np.pi / w0], w)
    elif kind == "JONSWAP":
        S = waveSpectrum(7, [1, w0, 3.3], w)
    elif kind == "Torsethaugen":
        S = waveSpectrum(8, [Hs, w0], w)
    else:
        raise ValueError(f"Unknown wave spectrum type {kind!r}")
    energy = np.concatenate(([0], np.cumsum((S[1:] + S[:-1]) / 2 * np.diff(w))))
    if not (np.all(np.isfinite(energy)) and energy[-1] > 0):
        raise ValueError("The spectrum must have finite positive energy")
    cdf = energy / energy[-1]
    unique, indices = np.unique(cdf, return_index=True)
    band = np.interp([0.005, 0.995], unique, w[indices])
    band = np.array([max(band[0], freqs[0]), min(band[1], freqs[-1])])
    if band[0] >= band[1]:
        raise ValueError("The spectrum band does not overlap the RAO range")
    retained = float(np.diff(np.interp(band, w, cdf))[0])
    if retained < 0.95:
        warnings.warn(
            f"RAO range limits the wave band to {retained:.1%} of spectral energy; "
            "the requested Hs is not fully represented",
            stacklevel=3,
        )
    n = environment["numFreqIntervals"]
    edges = np.linspace(band[0], band[1], int(n) + 1)
    if np.max(np.diff(np.interp(edges, w, cdf))) > 0.1 * retained:
        warnings.warn(
            "One frequency interval holds over 10% of the energy; consider "
            f"increasing numFreqIntervals (currently {n})",
            stacklevel=3,
        )
    return band, retained


def _drift_tables(drift: Mapping, Omega: Array, n_angles: int) -> list:
    freqs = np.asarray(drift["w"], dtype=float).ravel()
    if (
        freqs.size < 2
        or not np.all(np.isfinite(freqs))
        or np.any(freqs < 0)
        or np.any(np.diff(freqs) <= 0)
    ):
        raise ValueError("drift['w'] must be increasing, finite and nonnegative")
    if Omega[0] < freqs[0] or Omega[-1] > freqs[-1]:
        raise ValueError("The wave frequencies are outside the mean-drift data")
    if len(drift["coeff"]) != 3:
        raise ValueError("drift['coeff'] must hold surge, sway and yaw")
    tables = []
    for values in drift["coeff"]:
        values = np.asarray(values, dtype=float)
        if values.ndim == 2:
            values = values[:, :, None]
        if values.shape[:2] != (freqs.size, n_angles) or not np.all(
            np.isfinite(values)
        ):
            raise ValueError("Drift coefficients must be frequency x heading x speed")
        table = np.array(
            [np.interp(Omega, freqs, values[:, k, 0]) for k in range(n_angles)]
        ).T
        tables.append(np.hstack((table, table[:, :1])))
    return tables


def waveInitialization(
    vessel: Mapping,
    environment: Mapping,
    raoType: str = "force",
    *,
    rng: UniformSource | None = None,
) -> tuple[dict, WaveModel]:
    """Return ``(environment, waveModel)`` for the RAOs of ``vessel``.

    ``environment`` needs Hs, w0, spectrumType, numFreqIntervals, spreadingFlag
    and numDirections. Pass ``rng`` for repeatable results.

    MATLAB documentation
    --------------------
    From ``LIBRARY/environment/waveInitialization.m``:

    waveInitialization initializes a directional wave spectrum and RAO model.
    The function prepares the time-invariant data and initializes the phase
    history used by waveForceRAO or waveMotionRAO. When vessel.drift is
    available, it also prepares the signed mean wave-drift coefficients used
    by waveDriftRAO. Call it once before the simulation loop and pass waveModel
    to the selected RAO functions.

    Inputs:
      vessel      - Vessel structure containing main.g, headings, and forceRAO
                    or motionRAO
      environment - Wave-environment structure with the fields:
                      Hs               significant wave height (m)
                      w0               spectral peak frequency (rad/s)
                      spectrumType     'Modified PM', 'JONSWAP', or
                                       'Torsethaugen'
                      spreadingFlag    true for a directional spectrum
                      numFreqIntervals number of frequency intervals
                      numDirections    number of spreading directions
                    The frequency band is chosen automatically from the spectrum
                    and the available RAO data; numFreqIntervals is unchanged.
      raoType      - Optional RAO model: 'force' (default) or 'motion'

    Outputs:
      environment - Input structure augmented with S_M, Amp, Omega, mu,
                    frequencyBand, and retainedEnergyFraction
      waveModel   - Initialized wave spectrum, random phases, and interpolated
                    RAO tables used by waveForceRAO or waveMotionRAO and, when
                    supplied by the vessel dataset, signed mean-drift tables
                    for surge, sway, and yaw. The RAO functions return a
                    waveModel containing encounter-phase history; pass it to
                    the next call. For a submerged vessel, raoReferenceDepth
                    is the depth at which the hydrodynamic data were generated.

    The random-number generator is intentionally not set here. Use rng at the
    simulation or example level before calling waveInitialization when a
    repeatable wave realization is required.
    The automatic band targets the central 99% of spectral energy, clipped to
    the finite RAO range. A warning reports retention below 95% or a frequency
    interval containing over 10% of retained energy. Amplitudes are not rescaled
    to compensate for truncation. The component count remains user-selected.

    Original author: Thor I. Fossen
    Date:      2026-10-03
    Revisions:
      2026-10-14: Store the RAO reference depth for submerged-vessel loads.
      2026-10-26: Initialize explicit encounter-phase history for maneuvering.
      2026-10-27: Select an energy-based frequency band within the RAO data.
      2026-11-14: Initialize signed surge, sway, and yaw mean-drift tables.
    """
    rng = np.random.default_rng() if rng is None else rng
    kinds = {"force": "force", "forcerao": "force"}
    kinds |= {"motion": "motion", "motionrao": "motion"}
    if raoType.lower() not in kinds:
        raise ValueError("raoType must be 'force' or 'motion'")
    kind = kinds[raoType.lower()]
    data = vessel[f"{kind}RAO"]
    environment = dict(environment)
    Hs, w0 = environment["Hs"], environment["w0"]

    all_freqs = np.asarray(data["w"], dtype=float).ravel()
    keep = np.isfinite(all_freqs) & (all_freqs >= 0)
    if "veres" in vessel.get("roll", {}):
        keep &= np.abs(all_freqs - 10) > 10 * np.spacing(10.0)
    freqs = all_freqs[keep]
    if freqs.size < 2 or np.any(np.diff(freqs) <= 0):
        raise ValueError("At least two increasing finite RAO frequencies are required")
    if not (np.isfinite(w0) and w0 > 0 and np.isfinite(Hs) and Hs >= 0):
        raise ValueError("w0 must be positive and Hs nonnegative")
    if not freqs[0] < w0 < freqs[-1]:
        raise ValueError("The peak frequency must be inside the RAO range")

    band, retained = _spectrum_band(environment, freqs)
    environment["frequencyBand"] = band
    environment["retainedEnergyFraction"] = retained
    environment.pop("maxFreq", None)

    parameters = [Hs, w0]
    if environment["spectrumType"] == "JONSWAP":
        parameters.append(3.3)
    S_M, Omega, Amp, _, _, mu = waveDirectionalSpectrum(
        environment["spectrumType"],
        parameters,
        int(environment["numFreqIntervals"]),
        band[1],
        bool(environment["spreadingFlag"]),
        int(environment["numDirections"]),
        band[0],
        rng=rng,
    )
    environment.update(S_M=S_M, Omega=Omega, mu=mu, Amp=Amp)

    main = vessel["main"]
    reference_depth = 0.0
    if main.get("submerged") and np.isfinite(main.get("submergenceDepth", np.nan)):
        reference_depth = max(0.0, float(main["submergenceDepth"]))

    # Column-major, to draw the phases in the same order as MATLAB
    phases = 2 * np.pi * rng.random(Amp.size).reshape(Amp.shape, order="F")

    headings = np.asarray(vessel["headings"], dtype=float).ravel()
    RAO_re, RAO_im = [], []
    for dof in range(6):
        amp = np.asarray(data["amp"][dof], dtype=float)
        phase = np.asarray(data["phase"][dof], dtype=float)
        if amp.ndim == 2:
            amp, phase = amp[:, :, None], phase[:, :, None]
        for values, tables in ((np.cos, RAO_re), (np.sin, RAO_im)):
            component = amp[keep, :, 0] * values(phase[keep, :, 0])
            table = np.array(
                [np.interp(Omega, freqs, column) for column in component.T]
            ).T
            tables.append(np.hstack((table, table[:, :1])))  # periodic heading

    model = WaveModel(
        raoType=kind,
        S_M=S_M,
        Amp=Amp,
        Omega=Omega,
        mu=mu,
        g=float(main["g"]),
        randomPhases=phases,
        componentPhase=phases,
        raoAngles=np.append(headings, 2 * np.pi),
        RAO_re=RAO_re,
        RAO_im=RAO_im,
        raoReferenceDepth=reference_depth,
    )
    drift = vessel.get("drift")
    if drift is not None and len(drift):
        model.driftCoeff = _drift_tables(drift, Omega, headings.size)
        model.hasDriftRAO = True
        model.driftReference = drift.get("reference")
        model.driftAxes = drift.get("axes")
    return environment, model


def _prolate_added_mass(a: float, b: float) -> tuple[float, float]:
    eccentricity = np.sqrt(1 - (b / a) ** 2)
    if eccentricity < 0.01:
        e2 = eccentricity**2
        alphaX = 2 / 3 - 4 * e2 / 15 - 4 * e2**2 / 35 - 4 * e2**3 / 63
    else:
        log_ratio = np.log((1 + eccentricity) / (1 - eccentricity))
        alphaX = (
            (1 - eccentricity**2) / eccentricity**3 * (log_ratio - 2 * eccentricity)
        )
    alphaT = 1 - alphaX / 2
    return alphaX / (2 - alphaX), alphaT / (2 - alphaT)


def _force_factor(x: Array) -> Array:
    small = np.abs(x) < 0.05
    y = np.where(small, 1.0, x)
    series = 1 - x**2 / 10 + x**4 / 280 - x**6 / 15120
    return np.where(small, series, 3 * (np.sin(y) - y * np.cos(y)) / y**3)


def _moment_factor(x: Array) -> Array:
    small = np.abs(x) < 0.05
    y = np.where(small, 1.0, x)
    series = 1 / 5 - x**2 / 70 + x**4 / 2520 - x**6 / 166320
    exact = 3 * ((3 - y**2) * np.sin(y) - 3 * y * np.cos(y)) / y**5
    return np.where(small, series, exact)


def _complex_rao(H: Array) -> dict:
    """Store H (6, frequencies, headings) in the layout of the MATLAB cells."""
    return {
        "Re": [h.real.copy() for h in H],
        "Im": [h.imag.copy() for h in H],
        "amp": [np.abs(h) for h in H],
        "phase": [np.angle(h) for h in H],
    }


def spheroidRAO(
    vessel: Mapping | None,
    a: float,
    b: float,
    zn: float,
    includeDiffraction: bool = True,
) -> dict:
    """Add force RAOs of a submerged prolate spheroid at depth ``zn`` to ``vessel``.

    MATLAB documentation
    --------------------
    From ``LIBRARY/environment/spheroidRAO.m``:

    spheroidRAO computes 6-DOF first-order wave excitation loads for a fully
    submerged prolate spheroid.

    The output is stored in vessel.forceRAO.* using the same fields as the MSS
    toolbox (Re, Im, amp, phase), enabling direct use for time-domain wave
    reconstruction.

    The Froude-Krylov (FK) loads are computed from the exact incident-pressure
    integral. Diffraction can be included using a low-frequency (LF) added-mass
    approximation. Radiation effects are not included.

    INPUTS:
      vessel : existing vessel structure or [] to create a new structure
      a      : spheroid semi-major axis (a > b), half-length     [m]
      b      : spheroid semi-minor axis (radius)                 [m]
      zn     : depth of the spheroid center (zn > b)             [m]
      verbose: true -> plot excitation curves for 0-180 deg headings (optional)
      includeDiffraction: true -> add LF diffraction forces (default: true)

    OUTPUT (stored in vessel.forceRAO):
      vessel.forceRAO.w          : wave frequencies omega [rad/s]
      vessel.forceRAO.Re{dof}    : real(excitation)  [N/m or Nm/m]
      vessel.forceRAO.Im{dof}    : imag(excitation)  [N/m or Nm/m]
      vessel.forceRAO.amp{dof}   : abs(excitation)   [N/m or Nm/m]
      vessel.forceRAO.phase{dof} : angle(excitation) [rad]
      vessel.headings            : 0-350 deg in 10 deg steps [rad]
      vessel.forceRAO_FK          : FK contribution
      vessel.forceRAO_diffraction : LF diffraction contribution

    DOFs: 1=surge, 2=sway, 3=heave, 4=roll, 5=pitch, 6=yaw.

    ------------------------------------------------------------------------------
    THEORY - FIRST-ORDER FROUDE-KRYLOV EXCITATION
    ------------------------------------------------------------------------------
    The incident-wave dynamic pressure per unit wave amplitude is

      p = real(p_hat * exp(i * omega * t))
      p_hat = rho * g * exp(k * z) * exp(-i * k * xi)

    where k = omega^2 / g, z is positive upward, and

      xi = x * cos(beta) + y * sin(beta)

    The complex FK load on a closed body follows from the divergence theorem:

      F_hat = -integral_S(p_hat * n)dS = -integral_V(grad(p_hat))dV.

    For x^2/a^2 + y^2/b^2 + z^2/b^2 <= 1, define

      e      = sqrt(a^2 - b^2),  lambda = k * e * cos(beta)
      Phi    = 3 * (sin(lambda)-lambda * cos(lambda)) / lambda^3
      Psi    = 3 * ((3-lambda^2) * sin(lambda)-3 * lambda * cos(lambda)) / lambda^5
      V      = 4 * pi * a * b^2 / 3
      P      = rho * g * k * V * Phi * exp(-k * zn)
      Q      = rho * g * k^2 * V * e^2 * Psi * exp(-k * zn)

    The removable limits are Phi(0) = 1 and Psi(0) = 1/5. The generalized FK
    load used by waveForceRAO.m is

      [X Y Z K M N]' = [i * P * cos(beta), i * P * sin(beta), P, ...
                         0, i * Q * cos(beta), Q * cos(beta) * sin(beta)]'.

    In the LF limit, the incident-wave acceleration is nearly uniform over the
    body. The diffraction force is then approximated by

      F_diff = M_A * a_wave,

    where M_A is the unbounded-fluid translational added-mass matrix of the
    prolate spheroid. This correction applies to surge, sway, and heave. The
    rotational diffraction loads are zero at this order; finite-wavelength
    diffraction moments require a full diffraction solution. With
    P0 = rho*g*k*V*exp(-k*zn), the implemented diffraction RAO is

      [X_D Y_D Z_D K_D M_D N_D]' = ...
          [i * CAx * P0 * cos(beta), i * CAt * P0 * sin(beta), CAt * P0, 0, 0, 0]'

    The approximation is intended for ka << 1 and sufficient submergence that
    free-surface corrections to the unbounded-fluid added mass are small.
    ------------------------------------------------------------------------------
    EXAMPLES:
      vessel = spheroidRAO(vessel,a,b,zn);
      vessel = spheroidRAO([],2,1,5,true);
      vessel = spheroidRAO([],2,1,5,true,false);     % FK only

    Reference:
      Fossen, T. I. (2027). Handbook of Marine Craft Hydrodynamics and Motion
          Control, 3rd edition. John Wiley & Sons Ltd., Chichester, UK.
      Imlay, F. H. (1961). The Complete Expressions for Added Mass of a Rigid
          Body Moving in an Ideal Fluid. DTMB Report 1528.

    Original author: T. I. Fossen
    Date:         2025-11-12
    Revisions:
      2026-08-24 Corrected closed-surface FK loads and RAO phases. Added optional
                 LF added-mass diffraction forces.
    """
    vessel = dict(vessel or {})
    if not (a > b > 0 and np.isfinite(a)):
        raise ValueError("a and b must be finite and satisfy a > b > 0")
    if not (np.isfinite(zn) and zn > b):
        raise ValueError("zn must exceed b (fully submerged)")
    constant = mssConstants()
    g = vessel.get("main", {}).get("g", constant.g)
    rho = constant.rho_water

    omega = np.linspace(0.05, 4, 100)
    k = omega**2 / g
    beta = np.deg2rad(np.arange(0, 360, 10))
    volume = 4 * np.pi * a * b**2 / 3
    e2 = a**2 - b**2
    CAx, CAt = _prolate_added_mass(a, b)

    cb, sb = np.cos(beta)[None, :], np.sin(beta)[None, :]
    lam = k[:, None] * np.sqrt(e2) * cb
    P0 = (rho * g * k * np.exp(-k * zn) * volume)[:, None]
    P = P0 * _force_factor(lam)
    Q = (rho * g * k**2 * np.exp(-k * zn) * volume * e2)[:, None] * _moment_factor(lam)
    zero = np.zeros((omega.size, beta.size))
    FK = np.array(
        [1j * P * cb, 1j * P * sb, P + zero, zero, 1j * Q * cb, Q * cb * sb],
        dtype=complex,
    )
    diffraction = np.array(
        [
            1j * CAx * P0 * cb,
            1j * CAt * P0 * sb,
            CAt * P0 + zero,
            zero,
            zero,
            zero,
        ],
        dtype=complex,
    )
    excitation = FK + diffraction if includeDiffraction else FK

    vessel["headings"] = beta
    vessel["forceRAO"] = dict(vessel.get("forceRAO", {})) | _complex_rao(excitation)
    vessel["forceRAO"].update(
        w=omega,
        diffractionModel=(
            "low-frequency added-mass approximation" if includeDiffraction else "none"
        ),
        addedMass=rho * volume * np.diag([CAx, CAt, CAt]),
    )
    vessel["forceRAO_FK"] = _complex_rao(FK) | {"w": omega}
    vessel["forceRAO_diffraction"] = _complex_rao(diffraction) | {"w": omega}
    return vessel


class WaveResponse345(NamedTuple):
    t: Array
    z: Array  # heave (m)
    phi: Array  # roll (rad)
    theta: Array  # pitch (rad)


def waveresponse345(
    a: float,
    beta: float,
    T_0: float,
    zeta4: float,
    T4: float,
    GMT: float,
    Cb: float,
    U: float,
    L: float,
    B: float,
    T: float,
) -> WaveResponse345:
    """Steady-state heave, roll and pitch in regular waves (Jensen et al. 2004).

    ``a`` is the wave amplitude (m), ``beta`` the wave direction (rad, pi is head
    seas), ``T_0`` the wave period (s), ``zeta4`` and ``T4`` the roll damping
    ratio and natural period (s), ``GMT`` the transverse metacentric height (m),
    ``Cb`` the block coefficient, ``U`` the speed (m/s) and ``L``, ``B``, ``T``
    the length, breadth and draught (m). MATLAB plots the result over 20 s.

    The phases use atan as upstream does, so they jump by pi at resonance.

    MATLAB documentation
    --------------------
    From ``LIBRARY/environment/waveresponse345.m``:

    waveresponse345(a, beta,T_0, zeta4,T4,GMT, Cb, U, L, B, T) computes and
    plots the steady-state heave, roll and pitch responses for a ship in
    regular waves using closed-form formulae.

    Ex: waveresponse345(2, 75*pi/180, 10, 0.2, 6, 1, 0.65, 5, 82.8, 19.2, 6)

    Inputs:

    a      Wave amplitude (m)
    beta   Wave direction (rad) where beta = pi (i.e. 180 deg) is head seas
    T_0    Wave period (s) corresponding to the wave frequency w_0 = 2 pi/T_0
    zeta4  Relative damping factor in roll
    T4     Natural roll period (s)
    GMT    Transverse metacentric height (m)
    Cb     Block coefficient
    U      Ship speed (m/s)
    L      Length (m)
    B      Breadth (m)
    T      Draught (m)

    Reference:
      J. Juncher Jensen, A. E. Mansour and A. S. Olsen. Estimation of
      Ship Motions using Closed-form Expressions. Ocean Eng. 31, 2004, pp.61-85

    Original author: Thor I. Fossen
    Date:      2018-07-21
    Revisions:
      2019-05-04  Bug fixes
      2019-05-11  Updated formula for wn, removed bugs
    """
    constant = mssConstants()
    g, rho = constant.g, constant.rho_water
    nabla = Cb * L * B * T
    w_0 = 2 * np.pi / T_0
    k = w_0**2 / g
    w_e = w_0 - k * U * np.cos(beta)
    if w_e <= 0:
        raise ValueError("The formulae need a positive encounter frequency")

    k_e = abs(k * np.cos(beta))
    sigma = k_e * L / 2
    kappa = np.exp(-k_e * T)
    alpha = w_e / w_0
    A = 2 * np.sin(k * B * alpha**2 / 2) * np.exp(-k * T * alpha**2)
    f = np.sqrt((1 - k * T) ** 2 + (A**2 / (k * B * alpha**3)) ** 2)
    F = kappa * f * np.sin(sigma) / sigma
    G = kappa * f * (6 / L) * (1 / sigma) * (np.sin(sigma) / sigma - np.cos(sigma))

    wn = np.sqrt(g / (2 * T))
    zeta = (A**2 / (B * alpha**3)) * np.sqrt(1 / (8 * k**3 * T))

    w4 = 2 * np.pi / T4
    C44 = rho * g * nabla * GMT
    M44 = C44 / w4**2
    B44 = 2 * zeta4 * w4 * M44
    M = np.sin(beta) * np.sqrt(B44 * rho * g**2 / w_e)  # roll moment amplitude

    def oscillator(natural: float, damping: float) -> tuple[float, float]:
        Z = np.sqrt(
            (2 * natural * damping) ** 2 + (1 / w_e**2) * (natural**2 - w_e**2) ** 2
        )
        eps = np.arctan(2 * w_e * natural * damping / (natural**2 - w_e**2))
        return Z, eps

    t = 0.1 * np.arange(201)
    Z3, eps3 = oscillator(wn, zeta)  # heave and pitch share it
    z = (a * F * wn**2 / (Z3 * w_e)) * np.cos(w_e * t + eps3)
    theta = (a * G * wn**2 / (Z3 * w_e)) * np.sin(w_e * t + eps3)
    Z4, eps4 = oscillator(w4, zeta4)
    phi = ((M / C44) * w4**2 / (Z4 * w_e)) * np.cos(w_e * t + eps4)
    return WaveResponse345(t, z, phi, theta)
