"""Maneuvering and rudder-roll damping examples of ``mssExamples``."""

from collections.abc import Mapping
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from scipy.integrate import trapezoid
from scipy.interpolate import PchipInterpolator
from scipy.linalg import eig, eigvals, expm

from .._simulation import RandomSource
from ..craft.auv import remus100
from ..craft.ship import _container, container, mariner, tanker
from ..gnc.control import lqtracker
from ..hydro.maneuvering import computeManeuveringModel
from ..hydro.vessels import loadVessel
from ..library.maneuvering import (
    _zigzag_with_rudder,
    pullout,
    turncircle,
    zigzag6dof,
)
from ..library.plotting import BLUE, RED, Figure, figures, legend, panel
from ..library.wave_response import waveForceRAO, waveInitialization

Array = NDArray[np.float64]

_DATA = Path(__file__).parent / "data"


def exPullout(h: float = 0.1) -> dict:
    """Pullout tests of the Mariner (stable) and the Esso Osaka (unstable).

    Each entry is ``(t, r1, r2)`` with the yaw rates in deg/s.

    MATLAB documentation
    --------------------
    From ``mssExamples/exPullout.m``:

    The script performs a pullout maneuver for two different ships.

    Original author: Thor I. Fossen
    Date:     25th July 2001
    Revisions:
    """
    delta_c = np.deg2rad(20)
    x_tanker = [8.23, 0, 0, 0, 0, 0, 0, 80]
    return {
        "mariner": pullout(mariner, np.zeros(7), [delta_c], h),
        "tanker": pullout(tanker, x_tanker, [delta_c, 80, 200], h),
    }


def exTurnCircle(t_final: float = 700, t_rudderexecute: float = 100) -> dict:
    """Turning circles of the Mariner and the container ship.

    MATLAB documentation
    --------------------
    From ``mssExamples/exTurnCircle.m``:

    Generates the turning circle for two different ships.

    Original author: Thor I. Fossen
    Date:      21 Jul 2001
    Revisions:
      11 Jun 2003 - Rudder execute is changed from 15 to 35 deg (IMO regulations)
    """
    delta_c = -np.deg2rad(35)
    x_container = [8, 0, 0, 0, 0, 0, 0, 0, 0, 70]
    return {
        "mariner": turncircle(
            mariner, np.zeros(7), [delta_c], t_final, t_rudderexecute, 0.1
        ),
        "container": turncircle(
            container, x_container, [delta_c, 80], t_final, t_rudderexecute, 0.1
        ),
        "t_rudderexecute": t_rudderexecute,
    }


def exZigZag(t_final: float = 600, t_final_auv: float = 100) -> dict:
    """Zigzag tests of the Mariner (20-20), container (20-10) and Remus 100.

    ``delta_c`` holds the rudder commands (rad) of the two ships.

    MATLAB documentation
    --------------------
    From ``mssExamples/exZigZag.m``:

    Zigzag maneuvers for the Mariner-class cargo vessel, a container ship,
    and the Remus 100 AUV.

    Original author: Thor I. Fossen
    Date:      23 Jul 2001
    Revisions:
      16 Nov 2023 - Included the Remus 100 AUV
    """
    x_container = [8, 0, 0, 0, 0, 0, 0, 0, 0, 70]
    first, rudder1 = _zigzag_with_rudder(
        mariner, np.zeros(7), [0], t_final, 10, 0.1, (20, 20)
    )
    second, rudder2 = _zigzag_with_rudder(
        container, x_container, [0, 80], t_final, 10, 0.1, (20, 10)
    )
    return {
        "mariner": first,
        "container": second,
        "remus100": zigzag6dof(
            remus100, np.zeros(12), [0, 0, 300], t_final_auv, 10, 0.02, (20, 20)
        ),
        "delta_c": {"mariner": rudder1, "container": rudder2},
    }


def _linear_container(U: float) -> tuple[np.ndarray, np.ndarray]:
    """Linear model with state [v, p, r, phi, psi] used by exRRD1 and exRRD2."""
    L = 175.0
    T = np.diag([1, 1 / L, 1 / L])
    Tinv = np.diag([1, L, L])
    # Upstream has the two coupling terms of the first row the other way round
    # from the first column.
    M = np.array(
        [
            [0.01497, 0.0003525, -0.0002205],
            [-0.0002205, 0.0000210, 0],
            [0.0003525, 0, 0.000875],
        ]
    )
    N = np.array(
        [
            [0.012035, 0.00522, 0],
            [-0.000314, 0.0000075, 0.0000692],
            [0.0038436, -0.000213, 0.00243],
        ]
    )
    G = np.array([[0, 0.0000704, 0], [0, 0.0004966, 0], [0, 0.0001468, 0]])
    b = np.array([-0.002578, 0.0000855, 0.00126])

    Minv = np.linalg.inv(T @ M @ Tinv)
    A11 = -Minv @ ((U / L) * T @ N @ Tinv)
    A12 = -Minv @ ((U / L) ** 2 * T @ G @ Tinv)
    B1 = Minv @ ((U**2 / L) * T @ b)
    A = np.zeros((5, 5))
    A[:3, :3] = A11
    A[:3, 3:] = A12[:, 1:3]
    A[3, 1] = A[4, 2] = 1
    return A, np.concatenate((B1, [0, 0]))


def _transfer(A: Array, B: Array, C: Array, w: Array, integrators: int = 0) -> dict:
    """Frequency response and zeros, poles and gain of C (sI - A)^-1 B / s^n."""
    n = A.shape[0]
    s = 1j * w
    response = np.array([C @ np.linalg.solve(v * np.eye(n) - A, B) for v in s])
    response = response / s**integrators

    pencil = np.block([[A, B[:, None]], [C[None, :], np.zeros((1, 1))]])
    E = np.zeros((n + 1, n + 1))
    E[:n, :n] = np.eye(n)
    with np.errstate(divide="ignore", invalid="ignore"):
        alpha, beta = eig(pencil, E, right=False, homogeneous_eigvals=True)
    finite = np.abs(beta) > 1e-10 * np.maximum(np.abs(alpha), 1)
    zeros = alpha[finite] / beta[finite]
    poles = np.concatenate((eigvals(A), np.zeros(integrators)))
    markov, k = C @ B, 0
    while k < n - 1 and abs(markov) < 1e-14:
        k += 1
        markov = C @ np.linalg.matrix_power(A, k) @ B
    return {
        "mag": np.abs(response),
        "phase": np.unwrap(np.angle(response)),
        "zeros": zeros,
        "poles": poles,
        "gain": float(markov),
    }


def exRRD1(U: float = 7.0) -> dict:
    """Full and reduced-order roll and yaw transfer functions of a container ship.

    ``yaw`` and ``red_yaw`` include the integration from r to psi. The reduced
    models delete states, as ``modred`` with "del" does.

    MATLAB documentation
    --------------------
    From ``mssExamples/exRRD1.m``:

    exRRD1: Roll and sway-yaw transfer functions for the Son and Nomoto (1982)
    container ship.

    References:
      K. Son og K. Nomoto (1982). On the Coupled Motion of Steering and
      Rolling of a High Speed Container Ship, Naval Architect of
      Ocean Engineering 20:73-83. From J.S.N.A., Japan, Vol. 150, 1981.

    Original author: Thor I. Fossen
    Date:      2001-10-31
    Revisions:
    """
    A, B = _linear_container(U)
    A4, B4 = A[:4, :4], B[:4]
    w = np.logspace(-3, 0, 50)
    out = {"A": A, "B": B, "w": w}
    models = {
        "yaw": (2, [0, 1, 2, 3], 1),
        "roll": (3, [0, 1, 2, 3], 0),
        "red_yaw": (2, [0, 2], 1),
        "red_roll": (3, [0, 1, 3], 0),
    }
    for name, (output, keep, integrators) in models.items():
        C = np.eye(4)[output, keep]
        out[name] = _transfer(A4[np.ix_(keep, keep)], B4[keep], C, w, integrators)
    return out


def exRRD2(Ns: int = 20000, *, rng: RandomSource | None = None) -> dict:
    """LQ rudder-roll damping of a container ship in waves.

    Roll damping is on between the samples 6000 and 15000.

    MATLAB documentation
    --------------------
    From ``mssExamples/exRRD2.m``:

    exRRD2: Rudder-Roll Damping (RRD) system for the Son and Nomoto (1982)
    container ship. Calls the function 'RRDcontainer.m' at the end of the
    file, which includes wave-induced roll disturbances.

    References:
      K. Son og K. Nomoto (1982). On the Coupled Motion of Steering and
      Rolling of a High Speed Container Ship, Naval Architect of
      Ocean Engineering 20:73-83. From J.S.N.A., Japan, Vol. 150, 1981.

    Original author: Thor I. Fossen
    Date:      2001-10-31
    Revisions:
      2021-04-07 - Added function RRDcontainer.m to the end of the file
    """
    rng = np.random.default_rng(1) if rng is None else rng
    h, U0 = 0.05, 7.3
    A, B = _linear_container(U0)
    C = np.eye(5)[1:]
    Q = np.diag([10000, 1000, 10, 1])
    G1, G2 = lqtracker(A, B[:, None], C, Q, np.array([[5.0]]))
    G1, G2 = np.ravel(G1), np.ravel(G2)

    Kw, w_wave = 0.0001, 1.0
    Aw = np.array([[0, 1], [-(w_wave**2), -2 * 0.1 * w_wave]])
    Bw = np.array([0, Kw])

    x = np.zeros(12)
    x[0], x[9] = U0, 70
    xout = np.zeros((Ns + 1, 12))
    wf1, wf2 = 0.1, 0.05  # low-pass and high-pass filter frequencies
    xyawf, xrollf = np.zeros(3), np.zeros(2)
    psi_d = np.deg2rad(10)
    feedforward = G2 @ [0, 0, 0, psi_d]
    G_off = G1 * [1, 0, 1, 0, 1]  # no roll feedback
    for i in range(1, Ns + 2):
        phif1 = np.exp(-h * wf1)
        xyawf = phif1 * xyawf + (1 - phif1) * x[[1, 2, 5]]
        phif2 = np.exp(-h * wf2)
        xroll = x[6:8]
        yrollf = xrollf + xroll
        xrollf = phif2 * xrollf + (phif2 - 1) * xroll
        x_fb = np.array([xyawf[0], yrollf[0], xyawf[1], yrollf[1], xyawf[2]])
        gain = G1 if 6000 < i < 15000 else G_off
        u_ref = gain @ x_fb + feedforward

        xout[i - 1] = x
        xdot_ship = _container(
            x[:10],
            [u_ref, 70],
            delta_max=20,
            rate_max=20,
            roll_damping_variant=True,
            K_ext=x[10],
        )[0]
        xdot_wave = Aw @ x[10:12] + Bw * rng.standard_normal()
        x = x + h * np.concatenate((xdot_ship, xdot_wave))
    return {
        "t": h * np.arange(Ns + 1),
        "x": xout,
        "G1": G1,
        "G2": G2,
        "poles_open_loop": eigvals(A),
        "poles_closed_loop": eigvals(A + np.outer(B, G1)),
        "psi_d": psi_d,
    }


def exRRD3(N: int = 10000) -> dict:
    """Roll response of the container ship to a rudder pulse.

    MATLAB documentation
    --------------------
    From ``mssExamples/exRRD3.m``:

    exRRD3: Inverse response in roll due to right-half-plane zero
    (non-minimum phase) for the Son and Nomoto (1982) container ship.

    References:
      K. Son og K. Nomoto (1982). On the Coupled Motion of Steering and
      Rolling of a High Speed Container Ship, Naval Architect of
      Ocean Engineering 20:73-83. From J.S.N.A., Japan, Vol. 150, 1981.

    Original author: Thor I. Fossen
    Date:      2001-10-31
    Revisions:
    """
    h = 0.05
    x = np.array([7.3, 0, 0, 0, 0, 0, 0, 0, 0, 70.0])
    U = 7.3
    xout, speed = np.zeros((N + 1, 10)), np.zeros(N + 1)
    for i in range(1, N + 2):
        u_ref = np.deg2rad(10) if 1000 < i < 1500 else 0.0
        xout[i - 1], speed[i - 1] = x, U
        xdot, U = container(x, [u_ref, 70])
        x = x + h * xdot
    return {"t": h * np.arange(N + 1), "x": xout, "U": speed}


def compareVessel(
    vesselChoice: int,
    T_final: float = 300,
    *,
    rng: RandomSource | None = None,
) -> dict:
    """Cummins' equation against equivalent added mass and damping in waves.

    ``vesselChoice`` is 1 (supply vessel), 2 (S175 container ship) or 3
    (tanker). The velocities include the forward speed in surge.
    """
    rng = np.random.default_rng(1) if rng is None else rng
    h, T_memory = 0.05, 50.0
    if vesselChoice == 1:
        vessel = loadVessel("supply.mat")
        vesselType = "Supply vessel (82.8 m)"
        U = float(np.ravel(vessel["velocities"])[0])
    elif vesselChoice == 2:
        vessel = loadVessel(_DATA / "s175_speedDependent.mat")
        vesselType = "S175 Container Ship"
        vel_idx = 2
        U = float(np.ravel(vessel["velocities"])[vel_idx])
        for name in ("A", "B", "C"):
            vessel[name] = vessel[name][:, :, :, vel_idx]
    elif vesselChoice == 3:
        vessel = loadVessel("tanker.mat")
        vesselType = "Tanker"
        U = float(np.ravel(vessel["velocities"])[0])
    else:
        raise ValueError("vesselChoice must be 1, 2 or 3")

    T_126 = vessel["powerBased"]["T_126"]
    delta_zeta_345 = vessel["powerBased"]["delta_zeta_345"]
    psi, beta_wave = 0.0, np.deg2rad(135)
    omega_p = 1.0
    environment = {
        "Hs": 3,
        "w0": omega_p,
        "spectrumType": "JONSWAP",
        "spreadingFlag": False,
        "numFreqIntervals": 100,
        "numDirections": 1,
    }
    t = h * np.arange(int(np.floor(T_final / h + 1e-9)) + 1)
    nSteps = t.size
    memorySamples = int(np.count_nonzero(t <= T_memory))

    environment, waveModel = waveInitialization(vessel, environment, rng=rng)
    waveData = np.zeros((nSteps, 6))
    for i in range(nSteps):
        waveData[i], _, waveModel = waveForceRAO(t[i], waveModel, U, psi, beta_wave)

    vessel = computeManeuveringModel(vessel, omega_p, T_126, delta_zeta_345)
    Bv = np.diag(vessel["powerBased"]["Bv"])
    A_eq = np.diag(vessel["powerBased"]["A_eq"])
    B_eq = np.diag(vessel["powerBased"]["B_eq"])
    A, B, C_all, MRB = (np.asarray(vessel[n], float) for n in ("A", "B", "C", "MRB"))
    if A.ndim == 4:
        A, B = A[..., 0], B[..., 0]
    restoring = C_all[:, :, 0] if C_all.ndim == 3 else C_all[:, :, 0, 0]

    allFreqs = np.ravel(vessel["freqs"]).astype(float)
    at_infinity = np.abs(allFreqs - 10) < 10 * np.spacing(10.0)
    finiteIdx = np.isfinite(allFreqs) & ~at_infinity
    freqs = allFreqs[finiteIdx]
    if freqs.size < 2 or np.any(freqs < 0) or np.any(np.diff(freqs) <= 0):
        raise ValueError(
            "At least two increasing, nonnegative finite radiation frequencies "
            "are required"
        )
    limitIdx = np.flatnonzero(at_infinity if at_infinity.any() else finiteIdx)
    limitIdx = limitIdx[0] if at_infinity.any() else limitIdx[-1]
    freqs_uniform = np.linspace(freqs.min(), freqs.max(), 200)
    df = freqs_uniform[1] - freqs_uniform[0]

    eta_cummins, eta_eq, eta_dot, eta_ddot, eta_dot_eq = (
        np.zeros((nSteps, 6)) for _ in range(5)
    )
    for dof in range(6):
        B_w = B[dof, dof, finiteIdx]
        B_interp = PchipInterpolator(freqs, B_w)(freqs_uniform)
        A_inf, B_inf = A[dof, dof, limitIdx], B[dof, dof, limitIdx]

        K = np.zeros(nSteps)
        for k in range(memorySamples):
            K[k] = (
                (2 / np.pi)
                * np.sum((B_interp - B_inf) * np.cos(freqs_uniform * t[k]))
                * df
            )

        M = MRB[dof, dof] + A_inf
        C = restoring[dof, dof]
        F_ext = waveData[:, dof]
        eta_dof = np.zeros(nSteps)
        for k in range(1, nSteps - 1):
            first = max(0, k - memorySamples)
            memory = trapezoid(
                K[k - first :: -1] * eta_dot[first : k + 1, dof], t[first : k + 1]
            )
            eta_ddot[k, dof] = (
                F_ext[k] - C * eta_dof[k] - memory - (B_inf + Bv[dof]) * eta_dot[k, dof]
            ) / M
            eta_dot[k + 1, dof] = eta_dot[k, dof] + h * eta_ddot[k, dof]
            eta_dof[k + 1] = eta_dof[k] + h * eta_dot[k + 1, dof]
        eta_cummins[:, dof] = eta_dof

        # Equivalent model, discretized exactly with a zero-order hold
        M_eq = MRB[dof, dof] + A_eq[dof]
        augmented = np.zeros((3, 3))
        augmented[0, 1] = 1
        augmented[1] = [-C / M_eq, -(B_eq[dof] + Bv[dof]) / M_eq, 1 / M_eq]
        Phi = expm(augmented * h)
        Ad, Bd = Phi[:2, :2], Phi[:2, 2]
        xk = np.zeros(2)
        for k in range(1, nSteps - 1):
            xk = Ad @ xk + Bd * F_ext[k]
            eta_eq[k + 1, dof], eta_dot_eq[k + 1, dof] = xk

    eta_dot[:, 0] += U
    eta_dot_eq[:, 0] += U
    return {
        "vesselType": vesselType,
        "U": U,
        "t": t,
        "waveData": waveData,
        "eta_cummins": eta_cummins,
        "eta_eq": eta_eq,
        "eta_dot": eta_dot,
        "eta_dot_eq": eta_dot_eq,
    }


def exManeuveringModel(
    T_final: float = 300,
    *,
    rng: RandomSource | None = None,
) -> dict:
    """``compareVessel`` for the three vessels, keyed by vessel choice.

    ``rng`` makes the generator of each vessel, so that all three start from the
    same seed as upstream.

    MATLAB documentation
    --------------------
    From ``mssExamples/exManeuveringModel.m``:

    Compare the Cummins (1962) equation with the equivalent maneuvering model
    of Fossen (2025) in one response window per vessel. Both models simulate
    six uncoupled degrees of freedom with the same diagonal viscous damping
    and the same first-order JONSWAP wave loads computed from force RAOs.
    The approximation uses constant equivalent added mass and potential
    damping matrices computed as

      A_eq = ∫ A_U(ω) S_N(ω) dω
      B_eq = ∫ B_U(ω) S_N(ω) dω

    where

      S(ω)                 : Pierson-Moskowitz spectrum, Fossen (2025), Eq. (7)
      S_N(ω) = S(ω) / m_0  : Normalized wave spectrum
      m_0 = ∫ S(ω) dω      : Zero spectral moment
      A_U(ω) and B_U(ω)    : Added mass and damping matrices at speed U

    The weighted averages are evaluated by trapezoidal integration over the
    available finite hydrodynamic frequency range. The equivalence in kinetic
    energy and dissipated power is defined with respect to this weighting.

    Hydrodynamic data are from MSS-Capytaine for the supply vessel, legacy
    ShipX for the S175 container ship, and WAMIT for the tanker.

    References:
      Cummins, W. E. (1962). The impulse response function and ship motions.
        Schiffstechnik, 9(47), 101-109.

      Fossen, T. I. (2025). Maneuvering Coefficient Estimation from Frequency-
        Dependent Added Mass and Damping: A Power-Based Approach.
        Ocean Engineering, 341, 122494.

      Hasselmann, K., et al. (1973). Measurements of wind-wave growth and swell
        decay during the Joint North Sea Wave Project (JONSWAP).
        Deutsches Hydrographisches Institut, Hamburg.

    Original author: Thor I. Fossen
    Date:      2025-03-10
    Revisions:
      2026-10-28 Keep infinite-frequency limits out of the Cummins integration
                 grid and use the stored limits separately when available.
    """
    return {
        choice: compareVessel(choice, T_final, rng=None if rng is None else rng())
        for choice in (1, 2, 3)
    }


_TIME = "Time (s)"


def plotExPullout(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Yaw rates of the pullout tests: Mariner (figure 1) and tanker (figure 2)."""
    with figures(basename, display) as new:
        for number, ship in enumerate(("mariner", "tanker"), 1):
            t, r1, r2 = data[ship]
            figure = new(number, f"Pullout test, {ship}", (9, 5))
            axes = panel(
                figure, 1, 1, 1, xlabel=_TIME, title=f"Yaw rate r (deg/s), {ship}"
            )
            axes.plot(t, r1, color=BLUE, label="Rudder to one side")
            axes.plot(t, r2, "--", color=BLUE, label="Rudder to the other side")
            axes.plot(t, np.zeros(t.size), color=RED, linewidth=1)
            legend(axes)
    return new.figures


def plotExTurnCircle(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Plot the turning circles of the Mariner and the container ship.

    Figures 1 and 2 are the path and the yaw rate and speed of the Mariner, 3
    and 4 those of the container ship.
    """
    with figures(basename, display) as new:
        for first, ship in ((1, "mariner"), (3, "container")):
            run = data[ship]
            # MATLAB's sample round(t_rudderexecute / h), counted from 1
            execute = int(np.sum(run.t < data["t_rudderexecute"] - 0.05)) - 1
            turned = np.nonzero(np.floor(np.abs(run.psi) + 0.5) >= 90)[0][0]
            figure = new(first, f"Turning circle, {ship}", (8, 8))
            axes = panel(
                figure,
                1,
                1,
                1,
                xlabel="x-position",
                ylabel="y-position",
                title=f"Turning circle, {ship}",
            )
            start = run.x[execute], run.y[execute]
            axes.plot(run.x, run.y, color=BLUE, label="Path")
            axes.plot(*start, color=BLUE)
            axes.plot(*start, "*", color=RED, markersize=10, label="Rudder execute")
            axes.plot(
                run.x[turned], run.y[turned], "o", color=RED, label="90 deg heading"
            )
            axes.set_aspect("equal", adjustable="datalim")
            legend(axes)
            figure = new(first + 1, f"Yaw rate and speed, {ship}", (9, 7))
            for row, (values, title) in enumerate(
                ((run.r, "Yaw rate r (deg/s)"), (run.U, "Speed U (m/s)"))
            ):
                axes = panel(figure, 2, 1, row + 1, xlabel=_TIME, title=title)
                axes.plot(run.t, values)
    return new.figures


def plotExZigZag(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Plot the zigzag tests of the Mariner, container ship and Remus 100.

    Figures 1, 3 and 5 are the paths, and 2, 4 and 6 the heading, rudder angle
    and speed.
    """
    auv = data["remus100"]
    runs = []
    for ship in ("mariner", "container"):
        run = data[ship]
        delta = data["delta_c"][ship]
        runs.append((ship, run.t, run.x, run.y, run.psi, delta, run.U))
    north, east, psi = auv.states[:, 6], auv.states[:, 7], auv.states[:, 11]
    runs.append(("Remus 100", auv.t, north, east, np.rad2deg(psi), auv.delta_c, auv.U))
    with figures(basename, display) as new:
        for index, (name, t, north, east, psi, delta_c, U) in enumerate(runs):
            figure = new(2 * index + 1, f"Zigzag test, {name}", (8, 8))
            axes = panel(
                figure,
                1,
                1,
                1,
                xlabel="East",
                ylabel="North",
                title=f"Zigzag test, {name}",
            )
            axes.plot(east, north)
            axes.set_aspect("equal", adjustable="datalim")
            figure = new(2 * index + 2, f"Heading and speed, {name}", (9, 7))
            axes = panel(figure, 2, 1, 1, xlabel=_TIME, title=r"Yaw angle $\psi$ (deg)")
            axes.plot(t, psi, color=BLUE, label=r"$\psi$")
            axes.plot(t, np.rad2deg(delta_c), color=RED, label=r"$\delta_c$")
            legend(axes)
            axes = panel(figure, 2, 1, 2, xlabel=_TIME, title="Speed U (m/s)")
            axes.plot(t, U)
    return new.figures


def plotExRRD1(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Bode plot of the yaw and roll models of ``exRRD1``, full and decoupled."""
    w = data["w"]
    models = (
        ("yaw", ":", 1.5, "Yaw model", 0),
        ("red_yaw", "-", 1.5, "Decoupled yaw model", 0),
        ("roll", "-", 2.5, "Roll model", -180),
        ("red_roll", "-", 1.5, "Decoupled roll model", 0),
    )
    with figures(basename, display) as new:
        figure = new(1, "Yaw and roll models", (9, 8))
        gain = panel(figure, 2, 1, 1, xlabel="Frequency (rad/s)", title="Gain (dB)")
        phase = panel(figure, 2, 1, 2, xlabel="Frequency (rad/s)", title="Phase (deg)")
        for key, style, width, label, shift in models:
            model = data[key]
            gain.semilogx(
                w, 20 * np.log10(model["mag"]), style, linewidth=width, label=label
            )
            angle = np.rad2deg(model["phase"]) + shift
            phase.semilogx(w, angle, style, linewidth=width)
        gain.axis((0.001, 1, -40, 10))
        gain.legend(loc="lower left")
    return new.figures


def plotExRRD2(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Plot yaw, roll and rudder angle of the rudder-roll damping in ``exRRD2``."""
    t, x = data["t"], data["x"]
    with figures(basename, display) as new:
        figure = new(1, "Rudder-roll damping", (9, 8))
        axes = panel(figure, 3, 1, 1, xlabel=_TIME, title=r"Yaw angle $\psi$ (deg)")
        axes.plot(t, np.rad2deg(x[:, 5]), label=r"$\psi$")
        desired = np.full(t.size, np.rad2deg(data["psi_d"]))
        axes.plot(t, desired, linewidth=2, label=r"$\psi_d$")
        legend(axes)
        for row, (column, title) in enumerate(
            ((7, r"Roll angle $\phi$ (deg)"), (8, r"Rudder angle $\delta$ (deg)")), 2
        ):
            axes = panel(figure, 3, 1, row, xlabel=_TIME, title=title)
            axes.plot(t, np.rad2deg(x[:, column]))
    return new.figures


def plotExRRD3(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Plot the step response of the container ship in ``exRRD3``."""
    t, x = data["t"], data["x"]
    with figures(basename, display) as new:
        figure = new(1, "Rudder step response", (9, 8))
        axes = panel(
            figure,
            3,
            1,
            1,
            xlabel=_TIME,
            title="Roll and yaw angle for a 50 s step in rudder angle (deg)",
        )
        axes.plot(t, np.rad2deg(x[:, 5]), label=r"$\psi$ (yaw angle)")
        axes.plot(t, 10 * np.rad2deg(x[:, 7]), label=r"$10 \cdot \phi$ (roll angle)")
        legend(axes)
        axes = panel(figure, 3, 1, 2, xlabel=_TIME, title="Rudder angle (deg)")
        axes.plot(t, np.rad2deg(x[:, 8]))
        axes = panel(figure, 3, 1, 3, xlabel=_TIME, title="Ship speed (m/s)")
        axes.plot(t, data["U"])
    return new.figures


def plotExManeuveringModel(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Compare the Cummins and maneuvering models, one figure per vessel.

    Velocities are on the left and positions on the right.
    """
    velocities = ((0, "Surge velocity (m/s)"), (1, "Sway velocity (m/s)"))
    velocities += ((5, "Yaw velocity (deg/s)"),)
    positions = ((2, "Vertical (heave) position (m)"), (3, "Roll angle (deg)"))
    positions += ((4, "Pitch angle (deg)"),)
    with figures(basename, display) as new:
        for number, run in enumerate(data.values(), 1):
            t = run["t"]
            figure = new(number, run["vesselType"], (11, 9))
            figure.suptitle(run["vesselType"])
            for column, (names, rows) in enumerate(
                (
                    (("eta_dot", "eta_dot_eq"), velocities),
                    (("eta_cummins", "eta_eq"), positions),
                )
            ):
                for row, (dof, title) in enumerate(rows):
                    axes = panel(figure, 3, 2, 2 * row + column + 1, title=title)
                    for name, style, color, label in (
                        (names[0], "-.", BLUE, "Cummins equation"),
                        (names[1], "-", RED, "Maneuvering model"),
                    ):
                        values = run[name][:, dof]
                        if dof >= 3:
                            values = np.rad2deg(values)
                        axes.plot(t, values, style, color=color, label=label)
                    if dof == 2:
                        axes.invert_yaxis()  # heave is positive downwards
                    if row == 2:
                        axes.set_xlabel(_TIME)
                    legend(axes)
    return new.figures
