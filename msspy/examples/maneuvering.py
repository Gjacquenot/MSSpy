"""Maneuvering and rudder-roll damping examples of ``mssExamples``."""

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
from ..library.wave_response import waveForceRAO, waveInitialization

Array = NDArray[np.float64]

_DATA = Path(__file__).parent / "data"


def exPullout(h: float = 0.1) -> dict:
    """Pullout tests of the Mariner (stable) and the Esso Osaka (unstable).

    Each entry is ``(t, r1, r2)`` with the yaw rates in deg/s.
    """
    delta_c = np.deg2rad(20)
    x_tanker = [8.23, 0, 0, 0, 0, 0, 0, 80]
    return {
        "mariner": pullout(mariner, np.zeros(7), [delta_c], h),
        "tanker": pullout(tanker, x_tanker, [delta_c, 80, 200], h),
    }


def exTurnCircle(t_final: float = 700, t_rudderexecute: float = 100) -> dict:
    """Turning circles of the Mariner and the container ship."""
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
    """Roll response of the container ship to a rudder pulse."""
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
    """
    return {
        choice: compareVessel(choice, T_final, rng=None if rng is None else rng())
        for choice in (1, 2, 3)
    }
