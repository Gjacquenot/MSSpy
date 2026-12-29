"""Wave spectra ported from MSS ``LIBRARY/environment``."""

import math
import warnings

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .._simulation import UniformSource
from .constants import mssConstants

Array = NDArray[np.float64]


def encounter(chi: float, U: float, Omega: ArrayLike) -> Array:
    """Encounter frequency for speed ``U`` and encounter angle ``chi``.

    MATLAB documentation
    --------------------
    From ``LIBRARY/environment/encounter.m``:

    Function to transform from wave frequency to encounter frequency

    Usage: Omega_e = encounter(chi, U, Omega)

    Inputs:
      chi   - Encounter angle [rad], 0 for following seas, pi for head seas
      U     - Forward speed [m/sec]
      Omega - Vector of wave frequency values [rad/sec]

    Outputs:
      Omega_e - Vector of encounter frequency values [rad/sec]

    Reference:
      Fossen, T. I. (2027). Handbook of Marine Craft Hydrodynamics and Motion
      Control, 3rd ed., John Wiley & Sons Ltd., Chichester, UK.

    Created by: Thor I. Fossen
    Date: 2024-07-09
    """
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

    MATLAB documentation
    --------------------
    From ``LIBRARY/environment/waveSpectrum.m``:

    Function computing state-of-the-art wave spectra.

    Usage:
     S = waveSpectrum(spectrumType, Parameter, W, PlotFlag)

    Inputs:
     spectrumType - Spectrum type identifier
     Parameter    - Spectrum parameters
     W            - Column vector of wave frequencies [rad/s]
     PlotFlag     - 1 to plot the spectrum, 0 for no plot

    Output:
     S - Column vector of wave spectrum values [m^2 s]; evaluated at W(k)

    Spectrum Type and Parameters:
     1. Bretschneider (p1 = A, p2 = B)
     2. Pierson-Moskowitz (p1 = Vwind20)
     3. ITTC-Modified Pierson-Moskowitz (p1 = Hs, p2 = T0)
     4. ITTC-Modified Pierson-Moskowitz (p1 = Hs, p2 = T1)
     5. ITTC-Modified Pierson-Moskowitz (p1 = Hs, p2 = Tz)
     6. JONSWAP (p1=Vwind10, p2 = Fetch)
     7. JONSWAP (p1 = Hs, p2 = w0, p3 = gamma)
     8. Torsethaugen (p1 = Hs, p2 = w0)

    1. Bretschneider [6]
      p1 = A
      p2 = B
      S(w) = A * w^(-5) * exp(-B / w^4)

    2. Pierson-Moskowitz [5,6]
      p1 = Vwind20 - Average wind speed 20m above sea level (m/s)
      A = 8.1 ecp(-3 * g^2)
      B = 0.74 * (g / Vwind20)^4
      S(w) = A*w^(-5) * exp(-B / w^4)

    3. ITTC-Modified Pierson-Moskowitz [1]
      p1 = Hs - Significant wave height (Hs = 4 m0^1/2) (m)
      p2 = T0 - Modal period      (T0 = 2 pi /w0)       (s)
      A = 487 * Hs^2 / T0^4;
      B = 1949 / T0^4;
      S(w) = A * w^(-5) * exp(-B / w^4)

    4. ITTC-Modified Pierson-Moskowitz [1, 5]
      p1 = Hs - Significant wave height (Hs = 4 m0^1/2) (m)
      p2 = T1 - Average wave period (T1 = 2 pi * m0/m1) (s)
      A = 173 * Hs^2 / T1^4
      B = 691 / T1^4
      S(w) = A * w^(-5) * exp(-B / w^4)

    5. ITTC-Modified Pierson-Moskowitz [1, 5]
      p1 = Hs - Significant wave height (Hs = 4 m0^1/2) (m)
      p2 = Tz - Average zero-crossing period (T = 2 pi (m0/m1)^1/2) (s)
      A = 123 * Hs^2 / Tz^4
      B = 495 / Tz^4
      S(w) = A * w^(-5) * exp(-B / w^4)

    6. JONSWAP [2]
      p1 = Vwind10 - Wind speed 10m over sea surface (m/s)
      p2 = fetch   - Distance to geographical boundary, typically > 1000 (m)
      xtilde = g * fetch / Vwind10^2
      f0 = 3.5 * (g/Vwind10) * xtilde^(-0.33)
      w0 = 2 * pi * f0
      alpha = 0.076 * xtilde^(-0.22)
      gamma = 3.3
      sigma = 0.07  if w < w0, sigma=0.09 otherwise
      S(w) = S1 * S2
    where
      S1 = alpha * g^2 * (W^-5) * exp(-(5/4) * (w0/w)^4)
      S2 = gamma^(exp(-(w-w0)^2/(2*(sigma*w0)^2)))

    JONSWAP with DNV correction [3]
      p1 = Hs - Significant wave height (Hs = 4 sqrt(m0)) [m]
      p2 = w0 - Modal Freq. [rad/sec]
                Recommended: 1.25 < w0 * sqrt(Hs) < 1.75
      p3 = gamma - Peakedness factor (Between 1 and 5, usually 3.3)
                  Set to zero to use DNV formula
      alpha = (5/16) * Hs^2 * w0^4 / g^2
      sigma = 0.07  if w < w0, sigma=0.09 otherwise
      S(w) = S1 * S2
    where
       S1 = alpha * g^2 * W^(-5) * exp(-(5/4) * (w0/w)^4)
       S2 = gamma^(exp( -(w-w0)^2 / (2 * (sigma * w0)^2)) )

    8. Torsethaugen [4]
    The Torsethaugen spectrum is an empirical two peaked spectrum for swell
    and developing sea based on experimental data from the North Sea. For
    small peak frequencies, i.e.  0 < w0 <= 0.6 only one peak in the
    spectrum appears. Returns the spectral density function S of the
    Torsethaugen spectrum for the frequencies in the vector  W [rad/s].

       p1 = Hs  - significant wave height (m)
       p2 = w0  - Modal (peak) frequency (rad/s)

       S = waveSpectrum(8, [Hs, wo], W, PlotFlag) calls the function
       torsetSpectrum(Hs, wo, W), which computes S.

    References:

    [1] A.R.M.J Lloyd (1998) "Seakeeping: Ship Behaviour in Rough Weather."
        Published by A.R.M.J Lloyd, Gosport UK.ISBN 0-9532634-01
    [2] Ochi, M.K. (1998) "Ocean Waves, The stochastic Approach"
        Cambridge Ocean Technology Series, Vol 6,
        Cambridge University Press.
    [3] DNV-RP-C205: Environmental Conditions and Environmental Loads. Recommended
        Practice, Edition 2025-04, amended 2026-03. DNV, Høvik, Norway.
    [4] K. Torsethaugen (1996): "Model for a Doubly Peaked Wave Spectra"
        Sintef report no.: STF22 A96204 prepared for Norsk Hydro.
    [5] Fossen, T. I. (2027). Handbook of Marine Craft Hydrodynamics and Motion
        Control, 3rd ed., John Wiley & Sons Ltd., Chichester, UK.
    [6] Lewis E.V. "Principles of Naval Architecture volume  III
        Motions in Waves and Controllability." SNAME, 1989.

    Original author: Thor I. Fossen
    Date: 2024-07-07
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
    """Torsethaugen two-peak spectrum with peak frequency ``wo``.

    MATLAB documentation
    --------------------
    From ``LIBRARY/environment/torsetSpectrum.m``:

    The Torsethaugen spectrum is an empirical two peaked spectrum for swell and
    developing sea based on experimental data from the North Sea. For small peak
    frequencies, i.e.  0 < wmax <= 0.6 only one peak in the spectrum appears.
    Returns the spectral density function S of the Torsethaugen spectrum for
    the frequencies:  0 < w < wmax (rad/s).

    Outputs:
      S   - Vector of power spectral densities (m^2s)

    Inputs:
      Hs  - Significant wave height (m) - mean of the ones third highest waves
      wo  - Peak frequency (rad/s)
      W     - Vector of frequencies at which to calculate S

    Ref: K.Torsethaugen (1996): "Model for a Doubly Peaked Wave Spectra"
         Sintef report no.: STF22 A96204 prepared for Norsk Hydro.

         Torsethaugen, K. and Haver, S. (2004). Simplified double peak spectral
         model for ocean waves. Proc. 14th International Offshore and Polar
         Engineering Conference (ISOPE), Toulon, France, paper 2004-JSC-193.
         See the comment following Eq. (29) for the epsilon limits.

    Original author: G. Kleiven, Norsk Hydro
    Date:       2000-06-15
    Revisions:
      2001-07-06,Svein I. Sagatun, Norsk Hydro - minor revisions
      2001-10-14,Thor I. Fossen - IO compatible with the GNC toolbox
        2005-03-12 Øyvind Smogeli - Revised to comply with MSS,
                 added output consistency test
      2007-10-08 Øyvind Smogeli - Bug fix for scaling of spectrum magnitude
      2024-07-07 Thor I. Fossen - Code brush up and bug fixes
      2026-11-02 Enio Krizman - Limit eps_l and eps_u to 1 outside [Tl, Tu],
                 following Torsethaugen and Haver (2004), after Eq. (29).
    """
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

    MATLAB documentation
    --------------------
    From ``LIBRARY/environment/waveDirectionalSpectrum.m``:

    This function generates a directional wave spectrum

      S_M(Omega, mu) = S(Omega) * M(mu)

    where 'Omega' is the frequency vector and 'mu' is wave direction vector.
    The wave amplitudes 'Amp' for different spectrum types 'S(Omega)' and
    directional wave spectrum 'M(mu)' are also computed.

    The optional flag 'spreadingFlag' allows for the propagation of waves in
    multiple directions around a main propagation direction (mu = 0). When
    enabled, it spreads the energy over 'numDirections' wave directions
    within an angle range of [-pi/2, pi/2] from the wind direction, providing
    a more realistic representation of natural sea states.

    [S_M, Omega, Amp, S, M, mu] = waveDirectionalSpectrum(spectrumType, Parameters, ...
       numFreqIntervals, omegaMax, spreadingFlag, numDirections, omegaMin)

    INPUTS:
      spectrumType     - Type of wave spectrum, S(Omega),
                         ('Modified PM', 'JONSWAP', or 'Torsethaugen')
      Parameters       - Parameters for the wave spectrum [Hs, w0] or
                         [Hs, w0, gamma], where
                            Hs: Significant wave height
                            w0: Peak frequency
                            gamma: Peak enhancement factor (only for 'JONSWAP')
      numFreqIntervals - User-selected number of frequency intervals
      omegaMax         - Upper frequency bound (rad/s)
      omegaMin         - Optional lower frequency bound (rad/s), default 0
      spreadingFlag    - Optional flag for wave spreading (default is false)
      numDirections    - Number of wave directions (default is 16)

    OUTPUTS:

      S_M              - Matrix of wave spectrum with spreading
                         (frequencies x directions)
      Omega            - Random frequency in each interval around the midpoint,
                         confined to [-deltaOmega/2, deltaOmega/2]
      Amp              - Wave amplitudes
      S                - Optional wave spectrum S(Omega), wave elevation
                         power spectral density function
      M                - Optional wave directional spectrum, M(mu)
      mu               - Optional wave directions

    The function generates random frequencies within each interval deltaOmega
    and calculates the wave spectrum and amplitudes based on the given
    spectrum type.

    Examples:
      [S_M, Omega] = waveDirectionalSpectrum('Modified PM', [Hs, w0], 100, 4)
      [S_M, Omega] = waveDirectionalSpectrum('JONSWAP', [Hs, w0, gamma], 100, 4)
      [S_M, Omega] = waveDirectionalSpectrum('Torsethaugen', [Hs, w0], 100, 4)
      [S_M, Omega, Amp] = waveDirectionalSpectrum('Modified PM', [Hs, w0], 100, 4, true)
      [S_M, Omega, Amp] = waveDirectionalSpectrum('Modified PM', [Hs, w0], 100, 4, true,
      24)
      [S_M, Omega, Amp] = waveDirectionalSpectrum('JONSWAP', [Hs, w0, gamma], 100, 4,
      true, 24, 0.5)

    Reference:
      Fossen, T. I. (2027). Handbook of Marine Craft Hydrodynamics and Motion
      Control, 3rd ed., John Wiley & Sons Ltd., Chichester, UK.

    Original author: Thor I. Fossen
    Date:      2024-07-06
    Revisions:
      2026-10-07: Corrected the JONSWAP validity-range check (E. Krizman)
      2026-10-09: Changed the recommended JONSWAP range from an error to a warning.
      2026-10-27: Support an optional lower frequency bound, omegaMin.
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
