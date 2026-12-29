"""Wave spectra ported from MSS ``LIBRARY/environment``."""

import math
import warnings

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .._simulation import UniformSource
from .constants import mssConstants

Array = NDArray[np.float64]


def encounter(chi: float, U: float, Omega: ArrayLike) -> Array:
    """Encounter frequency for speed ``U`` and encounter angle ``chi``."""
    Omega = np.asarray(Omega, dtype=float)
    return Omega - Omega**2 * U * np.cos(chi) / mssConstants().g


def _jonswap_shape(W: Array, w0: float, peakedness: float) -> Array:
    sigma = np.where(W < w0, 0.07, 0.09)  # noqa: SIM300
    return peakedness ** np.exp(-((W - w0) ** 2) / (2 * (sigma * w0) ** 2))


def waveSpectrum(spectrumType: int, Parameter: ArrayLike, W: ArrayLike) -> Array:
    """Spectrum S(W) of one of the eight upstream types.

    1 Bretschneider ``(A, B)``, 2 Pierson-Moskowitz ``(V20,)``, 3 to 5 modified
    Pierson-Moskowitz ``(Hs, T)``, 6 JONSWAP ``(V10, fetch)``, 7 JONSWAP
    ``(Hs, w0, gamma)``, 8 Torsethaugen ``(Hs, w0)``.
    """
    g = mssConstants().g
    Parameter = np.atleast_1d(Parameter)  # MATLAB accepts a scalar for one value
    W = np.asarray(W, dtype=float).ravel().copy()
    if W[0] == 0:
        W[0] = 1e-4

    def two_parameter(A: float, B: float) -> Array:
        return A * W**-5 * np.exp(-B / W**4)

    if spectrumType == 1:
        return two_parameter(Parameter[0], Parameter[1])
    if spectrumType == 2:
        return two_parameter(8.1e-3 * g**2, 0.74 * (g / Parameter[0]) ** 4)
    if spectrumType in (3, 4, 5):
        c_A, c_B = {3: (487, 1949), 4: (173, 691), 5: (123, 495)}[spectrumType]
        Hs, T = Parameter[0], Parameter[1]
        return two_parameter(c_A * Hs**2 / T**4, c_B / T**4)
    if spectrumType == 6:
        V10, fetch = Parameter[0], Parameter[1]
        x = g * fetch / V10**2
        w0 = 2 * np.pi * 3.5 * (g / V10) * x**-0.33
        alpha = 0.076 * x**-0.22
        S = alpha * g**2 * W**-5 * np.exp(-(5 / 4) * (w0 / W) ** 4)
        return S * _jonswap_shape(W, w0, 3.3)
    if spectrumType == 7:
        Hs, w0, gamma = Parameter[0], Parameter[1], Parameter[2]
        alpha = (5 / 16) * Hs**2 * w0**4 / g**2
        if gamma < 1 or gamma > 7:  # DNV formula
            if gamma != 0:
                warnings.warn(
                    "gamma is outside the validity range, using DNV formula",
                    stacklevel=2,
                )
            k = 2 * np.pi / (w0 * np.sqrt(Hs))
            if k <= 3.6:
                gamma = 5
            elif k <= 5:
                gamma = np.exp(5.75 - 1.15 * k)
            else:
                gamma = 1
        S = alpha * g**2 * W**-5 * np.exp(-(5 / 4) * (w0 / W) ** 4)
        return (1 - 0.287 * np.log(gamma)) * S * _jonswap_shape(W, w0, gamma)
    if spectrumType == 8:
        return torsetSpectrum(Parameter[0], Parameter[1], W)
    raise ValueError("Wrong spectrum type identifier, spectrumType = 1, 2, ..., 8")


def _peak_parameters(n: float, m: float) -> tuple[float, float]:
    """Torsethaugen coefficients f1 and f2 of a peak with exponents n and m."""
    a1 = 4.1
    b1 = 2.0 * m**0.28 - 5.3
    c1 = -1.45 * m**0.1 + 0.96
    a2 = 2.2 / m**3.3 + 0.57
    b2 = -0.58 * m**0.37 + 0.53
    c2 = -1.04 / m**1.9 + 0.94
    return a1 * (n - b1) ** c1, a2 * n**b2 + c2


def _normalization(n: float, m: float) -> float:
    return 1.0 / ((1.0 / m) * math.gamma((n - 1) / m) / (n / m) ** ((n - 1) / m))


def _enhancement(g: float, f1: float, f2: float) -> complex:
    log_g = math.log(g)
    # A negative logarithm gives a complex number, as in MATLAB
    power = np.float64(log_g) ** f2 if log_g >= 0 else complex(log_g) ** f2
    return (1 + f1 * power) / g


def _peak(f: Array, period: float, n: float, m: float, peakedness: float) -> Array:
    fn = f * period
    below = np.flatnonzero(fn < 1)
    split = below[-1] + 1 if below.size else 0
    sigma2 = np.where(np.arange(f.size) < split, 2 * 0.07**2, 2 * 0.09**2)
    enhancement = peakedness ** np.exp(-((fn - 1) ** 2) / sigma2)
    return fn**-n * np.exp(-(n / m) * fn**-m) * enhancement


def torsetSpectrum(Hs: float, wo: float, W: ArrayLike) -> Array:
    """Torsethaugen two-peak spectrum with peak frequency ``wo``."""
    g = mssConstants().g
    W = np.asarray(W, dtype=float).ravel().copy()
    if W[0] == 0:
        W[0] = 1e-4
    if Hs <= 0:
        return np.zeros_like(W)

    Tp = 2 * np.pi / wo
    two_pi = 2 * np.pi
    kg, kg0, kg1, r = 35.0, 3.5, 1.0, 0.857
    k0, k00, m0 = 0.5, 3.2, 4.0
    tf = 6.6 * Hs ** (1.0 / 3)

    if Tp < tf:  # wind-dominated sea
        eps1 = min((tf - Tp) / (tf - 2.0 * Hs**0.5), 1)
        rpw = (1 - 0.7) * np.exp(-((eps1 / 0.5) ** 2)) + 0.7
        hsw, hss = rpw * Hs, np.sqrt(1.0 - rpw**2) * Hs
        tpw, tps = Tp, tf + 2.0
        sp = (two_pi / g) * hsw / Tp**2
        gammaw = kg * (1 + kg0 * np.exp(-Hs / kg1)) * sp**r
        gammas = 1.0
        nw, mw = k0 * np.sqrt(Hs) + k00, m0
        ns, ms = nw, max(mw, 1)
        g0s, g0w = _normalization(ns, ms), _normalization(nw, mw)
    else:  # swell-dominated sea
        epsu = min((Tp - tf) / (25 - tf), 1)
        rps = (1.0 - 0.6) * np.exp(-((epsu / 0.3) ** 2)) + 0.6
        hss, hsw = rps * Hs, np.sqrt(1.0 - rps**2) * Hs
        tps = Tp
        ns, ms = k0 * np.sqrt(Hs) + k00, m0
        nw, mw = ns, m0 * (1 - 0.7 * np.exp(-Hs / 3.0))
        s4 = 0.08 * (1 - np.exp(-Hs / 3.0))
        g0s, g0w = _normalization(ns, ms), _normalization(nw, mw)
        tpw = ((g0w * hsw**2) / (16 * s4 * 0.4**nw)) ** (1.0 / (nw - 1.0))
        sf = (two_pi / g) * Hs / tf**2
        gammaw = 1.0
        gammas = kg * (1 + kg0 * np.exp(-Hs / kg1)) * sf**r * (1.0 + 6.0 * epsu)

    agammaw = _enhancement(gammaw, *_peak_parameters(nw, mw))
    agammas = _enhancement(gammas, *_peak_parameters(ns, ms))
    f = W / two_pi
    scale_w = tpw * hsw**2 / 16 / two_pi
    scale_s = tps * hss**2 / 16 / two_pi
    S = g0w * agammaw * scale_w * _peak(f, tpw, nw, mw, gammaw) + (
        g0s * agammas * scale_s * _peak(f, tps, ns, ms, gammas)
    )
    if np.sum(np.imag(S)) != 0:
        warnings.warn(
            "Torsethaugen input outside validity range, output set to zero",
            stacklevel=2,
        )
        return np.zeros_like(W)
    return np.real(S)


def waveDirectionalSpectrum(
    spectrumType: str,
    Parameters: ArrayLike,
    numFreqIntervals: int,
    omegaMax: float,
    spreadingFlag: bool = False,
    numDirections: int = 16,
    omegaMin: float = 0.0,
    *,
    rng: UniformSource | None = None,
) -> tuple[Array, Array, Array, Array, Array, Array]:
    """Return ``(S_M, Omega, Amp, S, M, mu)`` with jittered frequencies.

    ``spectrumType`` is "Modified PM", "JONSWAP" or "Torsethaugen", and
    ``Parameters`` is ``[Hs, w0]``, plus gamma for JONSWAP. ``S_M`` and ``Amp``
    are (frequencies, directions) arrays. Pass ``rng`` for repeatable results.
    """
    if numFreqIntervals < 1 or omegaMin < 0 or not omegaMax > omegaMin:
        raise ValueError("Need numFreqIntervals >= 1 and omegaMax > omegaMin >= 0")
    rng = np.random.default_rng() if rng is None else rng
    Hs, w0 = Parameters[0], Parameters[1]

    if spreadingFlag:
        deltaDirections = np.pi / (numDirections - 1)
        mu = -np.pi / 2 + np.arange(numDirections) * deltaDirections
        mu = mu + (rng.random(numDirections) - 0.5) * deltaDirections
        mu = np.clip(mu, -np.pi / 2, np.pi / 2)
        M = (2 / np.pi) * np.cos(mu) ** 2
        M = M / np.sum((M[1:] + M[:-1]) / 2 * np.diff(mu))
    else:
        M = np.ones(1)
        mu = np.zeros(1)
        deltaDirections = 1.0

    deltaOmega = (omegaMax - omegaMin) / numFreqIntervals
    middle = omegaMin + (np.arange(numFreqIntervals) + 0.5) * deltaOmega
    Omega = middle + (rng.random(numFreqIntervals) - 0.5) * deltaOmega

    if spectrumType == "Modified PM":
        S = waveSpectrum(5, [Hs, 0.710 * 2 * np.pi / w0], Omega)
    elif spectrumType == "JONSWAP":
        if not 1.25 <= w0 * np.sqrt(Hs) <= 1.75:
            warnings.warn(
                "It is recommended to use 1.25 <= w0 * sqrt(Hs) <= 1.75",
                stacklevel=2,
            )
        S = waveSpectrum(7, [Hs, w0, Parameters[2]], Omega)
    elif spectrumType == "Torsethaugen":
        S = waveSpectrum(8, [Hs, w0], Omega)
    else:
        raise ValueError(f"Unknown wave spectrum type {spectrumType!r}")

    S_M = np.outer(S, M)
    Amp = np.sqrt(2 * S_M * deltaOmega * deltaDirections)
    return S_M, Omega, Amp, S, M, mu
