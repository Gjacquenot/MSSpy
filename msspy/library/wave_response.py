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
    """Accumulate the encounter phase up to time ``t`` (trapezoidal rule)."""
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
    """Return ``(tau_wave1, waveElevation, waveModel)``: 1st-order wave loads."""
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
    """Return ``(eta_WF, nu_WF, nudot_WF, waveElevation, waveModel)``."""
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
    """Return ``(tau_wave2, waveModel)``: mean wave drift loads in surge, sway, yaw."""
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
    """Add force RAOs of a submerged prolate spheroid at depth ``zn`` to ``vessel``."""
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
