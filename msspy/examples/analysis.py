"""Analysis examples: spectra, frequency responses and wave loads."""

from collections.abc import Mapping
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import least_squares
from scipy.signal import cont2discrete, lfilter, step

from .._simulation import RandomSource
from ..hydro.maneuvering import computeManeuveringModel
from ..hydro.vessels import loadVessel
from ..library.kinematics import Hmtrx
from ..library.motion_sickness import HMmsi, ISOmsi
from ..library.periods import vesselPeriods
from ..library.plotting import BLACK, BLUE, RED, Figure, figures, legend, panel
from ..library.wave_spectra import encounter, waveSpectrum

Array = NDArray[np.float64]


def exFFT(N: int = 30 * 60 * 500, *, rng: RandomSource | None = None) -> dict:
    """Spectra of a wave-like signal and a sinusoid sampled at 500 Hz.

    Fields: ``time``, the signals ``x1``, ``x2``, the frequencies ``w`` and the
    single-sided spectra ``P1`` (a row per signal), and the Bode magnitude
    ``mag`` of the wave filter at ``wout``.

    MATLAB documentation
    --------------------
    From ``mssExamples/exFFT.m``:

    This script estimates the wave encounter frequency by FFT. Time-domain
    data are generated using a wave spectrum transfer function. The FFT is
    used to compute the single-sided spectra for both signals, and the peak
    frequency of the spectra is estimated.

    Original author: Thor I. Fossen
    Date:      1 March, 2020
    Revisions:
    """
    rng = np.random.default_rng(1) if rng is None else rng
    we, fs, Kw, lam = 0.8, 500, 10, 0.1
    h = 1 / fs
    time = h * np.arange(N)
    num, den = [Kw, 0], [1, 2 * lam * we, we * we]
    wout = np.logspace(-1, 0.2, 1000)
    mag = np.abs(np.polyval(num, 1j * wout) / np.polyval(den, 1j * wout))
    numd, dend, _ = cont2discrete((num, den), h, method="zoh")
    x1 = lfilter(numd.ravel(), dend, rng.standard_normal(N))
    x2 = np.cos(we * time)

    n = 2 ** int(np.ceil(np.log2(N)))  # zero padding
    Y = np.fft.fft(np.vstack((x1, x2)), n, axis=1)
    P1 = np.abs(Y / N)[:, : n // 2 + 1]
    P1[:, 1:-1] *= 2
    w = 2 * np.pi * np.arange(n // 2) * fs / n
    return {
        "time": time,
        "x1": x1,
        "x2": x2,
        "w": w,
        "P1": P1,
        "wout": wout,
        "mag": mag,
    }


def exLinspec(Hs: float = 10, wo: float = 0.8) -> dict:
    """Fit a linear wave spectrum to three nonlinear ones.

    Fields: ``w``, and for each name in (PM, JONSWAP, Torsethaugen) the spectrum
    ``S_name``, the linear approximation ``P_name`` and its damping
    ``lambda_name``.

    MATLAB documentation
    --------------------
    From ``mssExamples/exLinspec.m``:

    exLinspec requires the MATLAB Optimization Toolbox.
    Linear approximation to PM, JONSWAP, and Torsethaugen spectra using
    nonlinear least-squares (NLS) curve fitting.

    Original author: Thor I. Fossen
    Date:      2001-08-15
    Revisions:
      2008-12-10  Use updated function wavespec.m
      2021-07-03  Function Slin.m added at the end of the file
      2024-07-07  Use new function waveSpectrum.m. Removed the global variable
    """
    w = 0.01 * np.arange(301)

    def Slin(lam: float, sigma: float) -> Array:
        return (
            4
            * (lam * wo * sigma) ** 2
            * w**2
            / ((wo**2 - w**2) ** 2 + 4 * (lam * wo * w) ** 2)
        )

    data = {"w": w}
    for name, spectrum, parameters in (
        ("PM", 3, [Hs, 2 * np.pi / wo]),
        ("JONSWAP", 7, [Hs, wo, 3.3]),
        ("Torsethaugen", 8, [Hs, wo]),
    ):
        S = waveSpectrum(spectrum, parameters, w)
        sigma = np.sqrt(S.max())
        fit = least_squares(
            lambda p, S=S, sigma=sigma: Slin(p[0], sigma) - S,
            [0.1],
            xtol=1e-12,
            ftol=1e-12,
        )
        lam = float(abs(fit.x[0]))
        data |= {f"S_{name}": S, f"P_{name}": Slin(lam, sigma), f"lambda_{name}": lam}
    return data


def exMDS(wn: float = 1) -> dict:
    """Step responses of mass-damper-spring systems.

    Fields: ``t1`` and ``y1`` for relative damping ``zeta1`` (a row each), and
    ``t2`` and ``y2`` for ``zeta2``, which ends with the undamped system.

    MATLAB documentation
    --------------------
    From ``mssExamples/exMDS.m``:

    The script plots the step response of a 2nd-order mass-damper-spring
    system.

    Original author: Thor I. Fossen
    Date:      16th June 2001
    Revisions:
    """
    data = {}
    for key, T_final, zetas in (("1", 20, [0.5, 1.0, 2.0]), ("2", 50, [0.1, 0.0])):
        t = np.linspace(0, T_final, 100 * T_final + 1)
        y = np.array(
            [step(([wn * wn], [1, 2 * z * wn, wn * wn]), T=t)[1] for z in zetas]
        )
        data |= {"t" + key: t, "y" + key: y, "zeta" + key: np.array(zetas)}
    return data


def exMSI() -> dict:
    """Motion sickness incidence and the ISO 2631-3 limits.

    Fields: the encounter frequencies ``w_e``, the accelerations ``a_z`` and the
    O'Hanlon-McCauley ``msi`` (a row per acceleration); the durations ``hours``
    with the ISO limits ``iso_a_z`` (a row each) at ``iso_w_e``.

    MATLAB documentation
    --------------------
    From ``mssExamples/exMSI.m``:

    The script plots the ISO 2631-1 (1997) and O'Hanlon and McCauley (1974)
    Motion Sickness Incidence curves

    Original author: Thor I. Fossen
    Date:      2001-11-05
    Revisions:
    """
    w_0 = 0.01 + 0.1 * np.arange(20)
    U, beta = 15, np.deg2rad(180)
    a_z = np.array([0.5, 1, 2, 3, 4, 5])
    w_e = encounter(beta, U, w_0)
    hours = np.array([0.5, 1, 2, 4, 8])
    limits = [ISOmsi(t) for t in hours]
    return {
        "w_e": w_e,
        "a_z": a_z,
        "msi": np.array([HMmsi(a, w_e) for a in a_z]),
        "hours": hours,
        "iso_a_z": np.array([limit[0] for limit in limits]),
        "iso_w_e": limits[0][1],
    }


def exNomoto() -> dict:
    """Bode data of the first- and second-order Nomoto models of two ships.

    The first ship is course stable and the second unstable. Fields: ``w``, and
    with a row per ship the responses ``H1``, ``H2`` (complex) and their
    unwrapped phases ``phase1``, ``phase2``.

    MATLAB documentation
    --------------------
    From ``mssExamples/exNomoto.m``:

    exNomoto uses base MATLAB or GNU Octave; no control toolbox is required.
    The script generates the Nomoto Bode plots of two MSS ships.

    Original author: Thor I. Fossen
    Date:     2001-06-19
    Revisions:
      2026-11-01 - Direct frequency response with continuous phase branches.
    """
    w = np.logspace(-4, 1, 500)
    s = 1j * w
    ships = ((118, 7.8, 18.5, 0.185), (-124.1, 16.4, 46.0, -0.019))
    data = {name: [] for name in ("H1", "H2", "phase1", "phase2")}
    for T1, T2, T3, K in ships:
        T = T1 + T2 - T3
        H1 = K / (s * (1 + T * s))
        H2 = K * (1 + T3 * s) / (s * (1 + T1 * s) * (1 + T2 * s))
        shift = 2 * np.pi if K < 0 else 0.0  # for a course unstable ship
        for name, H in (("1", H1), ("2", H2)):
            data["H" + name].append(H)
            data["phase" + name].append(np.unwrap(np.angle(H)) - shift)
    return {"w": w} | {name: np.array(value) for name, value in data.items()}


def exResonance() -> dict:
    """Resonance curves of the supply vessel in heave, roll and pitch.

    Fields: the frequency ratios ``wr``, the amplitudes ``heave``, ``roll``,
    ``roll_double`` (twice the roll damping) and ``pitch``, and the damping
    ratios ``zeta`` and natural frequencies ``omega_n`` of the three motions.

    MATLAB documentation
    --------------------
    From ``mssExamples/exResonance.m``:

    The script computes the responses in heave, roll, and pitch for a marine
    craft exposed to a regular wave. The closed-form solution of a linear
    mass-damper-spring system with sinusoidal forcing F sin(w_e t) is used.
    Harmonic oscillator:
      ..     .
    m x  + d x + k x = F sin(w_e t),     w_n = sqrt(k/m)

    The results are plotted as changes in amplitudes (1/Zm) for the
    frequency ratio w_e/w_n where Zm denotes the impedance.

    Original author: Thor I. Fossen
    Date:      2019-05-01
    Revisions:
      2026-10-27: Use vesselPeriods and undamped frequencies; fix heave scaling.
    """
    vessel = computeManeuveringModel(loadVessel("supply.mat"))
    A = vessel["A"] if vessel["A"].ndim == 3 else vessel["A"][..., 0]
    B = vessel["B"] if vessel["B"].ndim == 3 else vessel["B"][..., 0]
    Bv = np.asarray(vessel["powerBased"]["Bv"], dtype=float)
    Bv = Bv if Bv.ndim == 2 else Bv[:, :, 0]
    B = B + Bv[:, :, None]
    C = vessel["C"] if vessel["C"].ndim == 3 else vessel["C"][..., 0]
    _, zeta, _, omega_n = vesselPeriods(
        vessel["freqs"], vessel["MRB"], A, B, C[:, :, -1], "coupled"
    )

    wr = 0.01 * np.arange(251)

    def amplitude(z: float, wn: float) -> Array:
        w = wn * wr
        return wn**2 / np.sqrt(w**2 * (2 * z * wn) ** 2 + (wn**2 - w**2) ** 2)

    z3, z4, z5 = zeta[:3]
    w3, w4, w5 = omega_n[:3]
    return {
        "wr": wr,
        "heave": amplitude(z3, w3),
        "roll": amplitude(z4, w4),
        "roll_double": amplitude(2 * z4, w4),
        "pitch": amplitude(z5, w5),
        "zeta": np.array([z3, z4, z5]),
        "omega_n": np.array([w3, w4, w5]),
    }


def exRegularWaveEstimation() -> list[dict]:
    """Wave loads in regular waves from hydrostatics and from the force RAOs.

    Return a dictionary for the supply vessel and one for the Otter, with the
    fields of the MATLAB result: ``F_manual`` and ``F_RAO`` hold the heave
    force and the roll and pitch moments about CF.

    MATLAB documentation
    --------------------
    From ``mssExamples/exRegularWaveEstimation.m``:

    exRegularWaveEstimation compares manual regular-wave excitation estimates
    with MSS-Capytaine force RAOs for a supply vessel and the Maritime Robotics
    Otter USV at 80 kg. Both craft are at zero forward speed in deep water.

    Manual estimates:
      F3 = rho*g*Awp*A          (heave force in head seas)
      F4 = rho*g*nabla*GM_T*k*A (roll moment in beam seas)
      F5 = rho*g*nabla*GM_L*k*A (pitch moment in head seas)
    where A is wave amplitude, k = omega^2/g and omega = 2*pi/T.

    The MAT-files contain hydrostatic stiffness and force RAOs about the CG.
    Both are transformed to the center of flotation (CF) before comparison.
    Awp is recovered from the hydrostatic heave stiffness; the metacentric
    heights and displacement are read from vessel.main. No force RAOs are
    needed for the manual estimates. The six complex force RAOs are
    interpolated before shifting their moments from the CG to the CF.

    The Otter data use the approximate hull geometry included in MSS-Capytaine.
    This comparison illustrates the estimation methods; it is not a comparison
    with measured wave loads.

    Usage:
      exRegularWaveEstimation           % Print the comparison tables
      results = exRegularWaveEstimation; % Also return the computed values

    results contains the wave conditions, hydrostatic properties and the
    F_manual and F_RAO vectors, ordered as [F3; F4; F5], in N, Nm and Nm.
    The supply-vessel case uses A = 1 m and T = 20 s. This represents
    long-period swell: lambda = g*T^2/(2*pi) is approximately 625 m, about
    7.5 times the vessel length of 82.8 m. The wave height is 2*A = 2 m.
    This long-wave case is chosen to illustrate the hydrostatic estimates.
    The Otter case uses A = 0.1 m and T = 3 s, giving a wavelength of 14.05 m.
    Change these settings below to examine other waves.

    Reference:
      Fossen, T. I. (2027). Handbook of Marine Craft Hydrodynamics and Motion
      Control, 3rd ed., John Wiley & Sons Ltd., Chichester, UK, Chapter 4.

    Original author: Thor I. Fossen
    Date:      2026-10-30
    Revisions:
    """
    cases = (
        ("Supply vessel (82.8 m)", "supply.mat", 1.0, 20.0),
        ("Otter 80 kg", "otter_80kg.mat", 0.1, 3.0),
    )
    dofs = (2, 3, 4)
    beta_rel = np.array([np.pi, np.pi / 2, np.pi])
    results = []
    for name, file, A, T in cases:
        vessel = loadVessel(file)
        main = vessel["main"]
        g, rho, nabla = main["g"], main["rho"], main["nabla"]
        omega = 2 * np.pi / T
        k = omega**2 / g
        velocities = np.atleast_1d(vessel["velocities"])
        speed = int(np.flatnonzero(np.abs(velocities) < 1e-12)[0])
        w = np.ravel(vessel["forceRAO"]["w"])
        r_FG = np.ravel(main["CG"]) - np.ravel(main["CF"])
        H = Hmtrx(r_FG)
        C = vessel["C"] if vessel["C"].ndim == 3 else vessel["C"][..., speed]
        C_F = H.T @ C[:, :, 0] @ H
        Awp = C_F[2, 2] / (rho * g)
        GM_T, GM_L = main["GM_T"], main["GM_L"]
        F_manual = rho * g * A * np.array([Awp, nabla * GM_T * k, nabla * GM_L * k])
        headings = np.ravel(vessel["headings"])
        F_RAO = np.zeros(3)
        for n, dof in enumerate(dofs):
            error = np.abs(np.mod(headings - beta_rel[n] + np.pi, 2 * np.pi) - np.pi)
            heading = int(np.argmin(error))
            H_G = np.zeros(6, dtype=complex)
            for i in range(6):
                amp = np.asarray(vessel["forceRAO"]["amp"][i])
                phase = np.asarray(vessel["forceRAO"]["phase"][i])
                index = (slice(None), heading) + (speed,) * (amp.ndim - 2)
                H_G[i] = np.interp(omega, w, amp[index] * np.exp(1j * phase[index]))
            F_RAO[n] = A * abs((H.T @ H_G)[dof])
        results.append(
            {
                "name": name,
                "waveAmplitude": A,
                "wavePeriod": T,
                "omega": omega,
                "wavelength": 2 * np.pi / k,
                "beta_rel": beta_rel,
                "Awp": Awp,
                "GM_T": GM_T,
                "GM_L": GM_L,
                "F_manual": F_manual,
                "F_RAO": F_RAO,
            }
        )
    return results


def plotExFFT(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Plot the spectra of ``exFFT``, normalised to their peak in figure 1."""
    M = 600  # number of frequencies shown
    w, P1 = data["w"][:M], data["P1"][:, :M]
    with figures(basename, display) as new:
        figure = new(1, "Fast Fourier transform", (9, 7))
        axes = panel(
            figure,
            2,
            1,
            1,
            xlabel="Frequency (rad/s)",
            title="Normalized wave spectrum in the frequency domain",
        )
        axes.plot(w, P1[0] / P1[0].max(), label="FFT of the time series")
        axes.plot(data["wout"], data["mag"] / data["mag"].max(), label="Wave spectrum")
        legend(axes)
        axes = panel(
            figure,
            2,
            1,
            2,
            xlabel="Frequency (rad/s)",
            title="Normalized sinusoidal in the frequency domain",
        )
        axes.plot(w, P1[1])
    return new.figures


def plotExLinspec(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Plot the three wave spectra of ``exLinspec`` and their linear fits.

    All three panels are drawn; in MATLAB the ``clf`` inside ``waveSpectrum``
    leaves only the last one.
    """
    with figures(basename, display) as new:
        figure = new(1, "Linear wave spectrum", (9, 10))
        for row, (key, name) in enumerate(
            (
                ("PM", "Modified PM"),
                ("JONSWAP", "JONSWAP"),
                ("Torsethaugen", "Torsethaugen"),
            )
        ):
            axes = panel(
                figure,
                3,
                1,
                row + 1,
                xlabel=r"$\omega$ (rad/s)",
                ylabel=r"$S(\omega)$ (m$^2$ s)",
            )
            axes.plot(data["w"], data["S_" + key], label=f"{name} spectrum")
            axes.plot(data["w"], data["P_" + key], label="Linear approximation")
            legend(axes)
    return new.figures


def plotExMDS(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Plot the step responses of the mass-damper-spring systems of ``exMDS``."""
    with figures(basename, display) as new:
        figure = new(1, "Mass-damper-spring", (9, 7))
        for row in (1, 2):
            axes = panel(figure, 2, 1, row, xlabel="Time (s)", title="Step response")
            t, y, zeta = data[f"t{row}"], data[f"y{row}"], data[f"zeta{row}"]
            for response, z in zip(y, zeta, strict=True):
                axes.plot(t, response, label=rf"$\zeta$ = {z:.1f}")
            legend(axes)
    return new.figures


def plotExMSI(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Plot the motion sickness incidence of ``exMSI`` (O'Hanlon and ISO 2631)."""
    hours = ("30 MIN", "1 HR", "2 HRS", "4 HRS", "8 HRS")
    with figures(basename, display) as new:
        figure = new(1, "O'Hanlon and McCauley MSI", (9, 6))
        axes = panel(
            figure,
            1,
            1,
            1,
            xlabel=r"Frequency of encounter $\omega_e$ (rad/s)",
            ylabel="MSI (%)",
            title="Persons that become seasick during a 2 hours voyage",
        )
        for msi, a_z, marker in zip(data["msi"], data["a_z"], "xodhsv", strict=True):
            label = f"$a_z$ = {a_z:g} (m/s$^2$)"
            axes.plot(data["w_e"], msi, marker=marker, label=label)
        axes.legend(loc="upper left")

        figure = new(2, "ISO 2631 MSI", (9, 6))
        axes = panel(
            figure,
            1,
            1,
            1,
            xlabel=r"Frequency of encounter $\omega_e$ (rad/s)",
            ylabel=r"$a_z$ (m/s$^2$)",
            title="ISO 2631 Motion Sickness Incidence (MSI)",
        )
        for a_z, name, marker in zip(data["iso_a_z"], hours, "^*dso", strict=True):
            axes.plot(data["iso_w_e"], a_z, marker=marker, label="ISO " + name)
        legend(axes)
    return new.figures


def plotExNomoto(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Bode plots of the first- and second-order Nomoto models of ``exNomoto``."""
    w = data["w"]
    with figures(basename, display) as new:
        figure = new(1, "Nomoto models", (9, 11))
        for ship, name in enumerate(("Mariner-class cargo vessel", "Tanker")):
            gain = panel(figure, 4, 1, 2 * ship + 1, ylabel="Gain (dB)", title=name)
            phase = panel(figure, 4, 1, 2 * ship + 2, ylabel="Phase (deg)")
            for order, style, color, label in (
                (1, "--", BLUE, "1st-order model"),
                (2, "-", RED, "2nd-order model"),
            ):
                H, angle = data[f"H{order}"][ship], data[f"phase{order}"][ship]
                gain.semilogx(
                    w, 20 * np.log10(np.abs(H)), style, color=color, label=label
                )
                phase.semilogx(w, np.rad2deg(angle), style, color=color, label=label)
            legend(gain)
            legend(phase)
        phase.set_xlabel("Frequency (rad/s)")
    return new.figures


def plotExResonance(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Plot the resonance amplitudes in heave, roll and pitch of ``exResonance``."""
    wr, zeta, omega = data["wr"], data["zeta"], data["omega_n"]
    with figures(basename, display) as new:
        figure = new(1, "Resonance", (10, 6))
        axes = panel(
            figure,
            1,
            1,
            1,
            xlabel="$w_e/w_n$",
            title="Amplitude = $w_i^2 / (Z_m w_e)$",
        )
        for name, style, width, color, label, dof in (
            ("heave", "-.", 2, BLUE, "Heave", 0),
            ("roll", "-", 2, RED, "Roll", 1),
            ("roll_double", "-", 1, RED, "Roll", 1),
            ("pitch", ":", 2, BLACK, "Pitch", 2),
        ):
            z = zeta[dof] * (2 if name == "roll_double" else 1)
            text = f"{label}: damping {z:.2f}, nat. frequency {omega[dof]:.2f}"
            axes.plot(wr, data[name], style, linewidth=width, color=color, label=text)
        legend(axes)
    return new.figures
