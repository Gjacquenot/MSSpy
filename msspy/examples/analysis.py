"""Analysis examples: spectra, frequency responses and wave loads."""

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
from ..library.wave_spectra import encounter, waveSpectrum

Array = NDArray[np.float64]


def exFFT(N: int = 30 * 60 * 500, *, rng: RandomSource | None = None) -> dict:
    """Spectra of a wave-like signal and a sinusoid sampled at 500 Hz.

    Fields: ``time``, the signals ``x1``, ``x2``, the frequencies ``w`` and the
    single-sided spectra ``P1`` (a row per signal), and the Bode magnitude
    ``mag`` of the wave filter at ``wout``.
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
