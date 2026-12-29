"""Moving-mass, gyrostabilizer and position-control examples of ``mssExamples``."""

import warnings
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from .._simulation import RandomSource
from ..craft.hydrovessel import hydroVessel
from ..craft.ship import northernClipper
from ..gnc.control import PIDnonlinearMIMO
from ..gnc.utils import sat
from ..hydro.maneuvering import computeManeuveringModel
from ..hydro.vessels import loadVessel
from ..library.kinematics import Rzyx, ssa
from ..library.numerical_methods import rk4
from ..library.plotting import BLACK, BLUE, RED, Figure, figures, legend, panel
from ..library.wave_response import waveForceRAO, waveInitialization

Array = NDArray[np.float64]


def exMovingMass(T: float = 120) -> dict:
    """Pitch control of a slender vehicle with a moving mass."""
    m_h, m_p, d_p, g = 30.9, 1.0, 0.1, 9.81
    W = (m_h + m_p) * g
    M55, zG = 7.8273, 0.02
    xmax, xb, kb = 0.30, 0.22, 5e3

    Ktheta0 = zG * W
    Dtheta = 2 * 0.15 * M55 * np.sqrt(Ktheta0 / M55)
    wn_th, zeta_th = 0.5, 1.0
    Kp_th = M55 * wn_th**2
    Kd_th = max(2 * zeta_th * M55 * wn_th - Dtheta, 0)
    wn_x, zeta_x = 1.0, 1.0
    Kp_x = m_p * wn_x**2
    Kd_x = max(2 * zeta_x * m_p * wn_x - d_p, 0)

    h = 0.01
    t = h * np.arange(int(np.floor(T / h + 1e-9)) + 1)
    N = t.size
    theta, q, xP, vP, xPd, tau_p, tau_ca = (np.zeros(N) for _ in range(7))
    theta_d = np.where(t >= T / 2, np.deg2rad(10), np.deg2rad(-30))

    last = N
    for k in range(N - 1):
        b5 = -m_p * g * np.cos(theta[k])
        error = theta[k] - theta_d[k]
        e_theta = np.arctan2(np.sin(error), np.cos(error))
        xPd[k] = (Ktheta0 * np.sin(theta[k]) - Kp_th * e_theta - Kd_th * q[k]) / b5
        xPd[k] = max(min(xPd[k], xmax), -xmax)

        tau_ca[k] = -kb * np.sign(xP[k]) * max(0, abs(xP[k]) - xb) ** 3
        tau_p[k] = -Kp_x * (xP[k] - xPd[k]) - Kd_x * vP[k] + tau_ca[k]

        vP[k + 1] = vP[k] + h * (tau_p[k] - d_p * vP[k]) / m_p
        xP[k + 1] = xP[k] + h * vP[k + 1]
        theta_ddot = (b5 * xP[k] - Dtheta * q[k] - Ktheta0 * np.sin(theta[k])) / M55
        q[k + 1] = q[k] + h * theta_ddot
        theta[k + 1] = theta[k] + h * q[k + 1]

        if abs(xP[k + 1]) > xmax:
            warnings.warn(
                f"Moving mass exceeded physical limit at t = {t[k + 1]:.2f} s",
                stacklevel=2,
            )
            last = k + 2
            break

    for held in (xPd, tau_p, tau_ca):
        held[last - 1] = held[max(last - 2, 0)]
    series = {
        "t": t,
        "theta": theta,
        "theta_d": theta_d,
        "q": q,
        "xP": xP,
        "vP": vP,
        "xPd": xPd,
        "tau_p": tau_p,
        "tau_ca": tau_ca,
    }
    return {name: value[:last] for name, value in series.items()} | {"xmax": xmax}


def _hull_with_gyro(
    x: Array,
    tauExt: Array,
    vessel: Mapping,
    Vc: float,
    betaVc: float,
    gyro: Mapping,
    gyroEnabled: bool,
) -> tuple[Array, float, float]:
    """State derivative of x = [nu, eta, gimbal angle, gimbal rate]."""
    alpha, v, p = x[12], x[13], x[3]
    c = np.cos(alpha)
    tauExt = np.array(tauExt, dtype=float)
    if gyroEnabled:
        tauExt[3] -= gyro["K_g"] * c * v
    hullDot = hydroVessel(x[:12], tauExt, vessel, Vc, betaVc)

    gimbalDot = np.zeros(2)
    tauCommand = tauApplied = 0.0
    if gyroEnabled:
        ratio = gyro["k"] / gyro["K_g"]
        sigma = ratio * c * p
        sigmaDot = ratio * (c * hullDot[3] - p * v * np.sin(alpha))
        vDesired = sigma - gyro["lambda"] * alpha
        d = gyro["B_g"] + gyro["D_g"] * abs(v)
        gravity = gyro["G_g"] * np.sin(alpha)

        tauCommand = (
            gyro["I_g"] * (sigmaDot - gyro["lambda"] * v)
            + d * vDesired
            + gravity
            - gyro["K_v"] * (v - vDesired)
        )
        tauApplied = float(sat(tauCommand, gyro["tauMax"]))
        gimbalDot = np.array(
            [v, (gyro["K_g"] * c * p + tauApplied - gravity - d * v) / gyro["I_g"]]
        )
    return np.concatenate((hullDot, gimbalDot)), tauCommand, tauApplied


def exUSVgyrostab(
    T_final: float = 120,
    rmsStart: float = 30,
    *,
    rng: RandomSource | None = None,
) -> dict:
    """A survey USV in waves with dynamic positioning, with and without a gyro.

    ``rollRMS`` (gyro off and on, in rad) is evaluated from ``rmsStart``.
    """
    rng = np.random.default_rng(1) if rng is None else rng
    h = 0.01
    etaRef, wn, zeta, T_f = np.zeros(3), np.diag([0.3, 0.3, 0.6]), np.eye(3), 8.0

    environment = {
        "Hs": 0.20,
        "w0": 3.4,
        "beta_wave": etaRef[2] + np.deg2rad(120),  # bow-quarter seas
        "spectrumType": "JONSWAP",
        "spreadingFlag": False,
        "numFreqIntervals": 128,
        "numDirections": 1,
        "Vc": 0.0,
        "betaVc": 0.0,
    }

    pmPeak = 3.4
    rotorMass, rotorRadii = 60.0, np.array([0.12, 0.24])
    spinRate = 8000 * 2 * np.pi / 60
    gyro = {
        "K_g": 0.5 * rotorMass * np.sum(rotorRadii**2) * spinRate,
        "I_g": 5.0,
        "G_g": 80.0,
        "B_g": 16.0,
        "D_g": 4.0,
        "lambda": 0.6,
        "alphaMax": np.deg2rad(60),
        "tauMax": 1000.0,
    }

    data = loadVessel("surveyUSV.mat")
    pb = data["powerBased"]
    vessel = computeManeuveringModel(
        data,
        pmPeak / (4 * 0.74 / 5) ** (1 / 4),
        pb["T_126"],
        pb["delta_zeta_345"],
    )
    for name, value in zip(
        ("kappa_4", "kappa_5", "kappa_6"), pb["nonlinear_456"], strict=True
    ):
        vessel[name] = value

    targetRollZeta, rollGainScale = 0.25, 3
    b = vessel["D"][3, 3]
    nominalK = 2 * targetRollZeta * np.sqrt(vessel["M"][3, 3] * vessel["G"][3, 3]) - b
    if not (b > 0 and nominalK > 0):
        raise ValueError(
            "Choose positive roll damping and a target above the hull damping ratio."
        )
    gyro["k"] = rollGainScale * nominalK
    gyro["K_v"] = 1.5 * gyro["K_g"] ** 2 * (b + nominalK) / (4 * b * nominalK)

    t = h * np.arange(int(np.floor(T_final / h + 1e-9)) + 1)
    environment, waveModel = waveInitialization(vessel, environment, "force", rng=rng)
    waveLoads, waveElevation = np.zeros((t.size, 6)), np.zeros(t.size)
    for j in range(t.size):
        waveLoads[j], waveElevation[j], waveModel = waveForceRAO(
            t[j], waveModel, 0, etaRef[2], environment["beta_wave"]
        )

    def simulate(gyroEnabled: bool) -> dict:
        pid = PIDnonlinearMIMO()
        x = np.zeros(14)
        x[[6, 7, 11]] = etaRef
        trace, torque = np.zeros((t.size, 14)), np.zeros((t.size, 2))
        last, limit = t.size, False
        for j in range(t.size):
            if abs(x[12]) >= gyro["alphaMax"]:
                warnings.warn(
                    f"Gimbal travel reached its limit near t = {t[j]:.2f} s.",
                    stacklevel=3,
                )
                last, limit = j, True
                break
            tauDP = pid(x[6:12], x[:6], etaRef, vessel["M"], wn, zeta, T_f, h)
            tauExt = tauDP + waveLoads[j]
            args = (
                tauExt,
                vessel,
                environment["Vc"],
                environment["betaVc"],
                gyro,
                gyroEnabled,
            )
            torque[j] = _hull_with_gyro(x, *args)[1:]
            trace[j] = x
            if j < t.size - 1:
                x = rk4(lambda state, *a: _hull_with_gyro(state, *a)[0], h, x, *args)
        return {
            "t": t[:last],
            "x": trace[:last],
            "tauCommand": torque[:last, 0],
            "tauApplied": torque[:last, 1],
            "travelLimitReached": limit,
        }

    off, on = simulate(False), simulate(True)
    evaluation = t >= rmsStart
    rollRMS, reduction = np.full(2, np.nan), np.nan
    if not on["travelLimitReached"] and evaluation.any():
        roll = np.column_stack((off["x"][evaluation, 9], on["x"][evaluation, 9]))
        rollRMS = np.sqrt(np.mean(roll**2, axis=0))
        if rollRMS[0] > 0:
            reduction = 100 * (1 - rollRMS[1] / rollRMS[0])
    return {
        "gyroOff": off,
        "gyroOn": on,
        "rollRMS": rollRMS,
        "rollReductionPercent": reduction,
        "t": t,
        "waveElevation": waveElevation,
        "waveLoads": waveLoads,
        "environment": environment,
        "vessel": vessel,
        "gyro": gyro,
        "rmsStart": rmsStart,
    }


def exWOPC(flag: int = 0, T_final: float = 10800) -> dict:
    """Weather-optimal position control of a supply vessel.

    ``flag`` is 0 for the fully actuated and 1 for the underactuated vessel.
    """
    if flag not in (0, 1):
        raise ValueError("flag must be 0 or 1")
    h = 0.05
    t = h * np.arange(int(np.floor(T_final / h + 1e-9)) + 1)
    nSteps = t.size

    R_d = 50.0  # desired virtual-circle radius (m)
    p_d = np.zeros(2)
    w_n = 1e5 * np.array([0.0, -1.0, 0.0])  # constant load in NED

    M, D = northernClipper()[2:]
    omega_n = np.array([0.05, 0.1, 0.025])
    zeta = np.array([1.0, 0.5, 1.0])

    T_d = np.array([[-1, 0, 0], [0, -1 / R_d, -1]])
    M_task = np.linalg.solve(T_d @ np.linalg.solve(M, T_d.T), np.eye(2))
    Omega_task = np.diag(omega_n[[0, 2]])
    K_p = Omega_task @ M_task @ Omega_task
    K_d = 2 * np.diag(zeta * omega_n * np.diag(M))
    if flag == 1:
        K_d[1, 1] = 0
    Lambda = Omega_task / 10
    K_i = K_p @ Lambda
    k_0 = np.min(np.diag(Lambda)) / 2
    K_0 = M[0, 0] * k_0**2 * np.eye(2)

    B = np.array(
        [
            [0, 0, 0, 0, 31.2, 31.2],
            [3.2, 3.2, 3.2, 3.2, 0, 0],
            [96, 70.4, -70.4, -96, -249.6, 249.6],
        ]
    )

    eta = np.array([50.0, -20.0, 0.0])
    nu = np.zeros(3)
    p_0 = p_d.copy()
    e_I = np.zeros(2)

    rho_min = 1.0  # guard for the polar singularity
    angularError = relativeAnglePrevious = 0.0
    antipodalHysteresis = np.deg2rad(5)

    widths = {
        "nu": 3,
        "eta": 3,
        "p0": 2,
        "positionError": 2,
        "xError": 2,
        "integralError": 2,
        "sigma": 2,
        "n": 6,
        "nCommand": 6,
        "tauControl": 3,
        "tauDisturbance": 3,
    }
    log = {name: np.zeros((nSteps, width)) for name, width in widths.items()}

    for i in range(nSteps):
        delta_p = eta[:2] - p_0
        rho = max(np.linalg.norm(delta_p), rho_min)
        gamma = np.arctan2(delta_p[1], delta_p[0])
        x_2 = gamma - eta[2]

        relativeAngle = x_2 + np.pi
        if i == 0:
            q0 = ssa(relativeAngle)
            angularError = q0 + 2 * np.pi if q0 < -np.pi + antipodalHysteresis else q0
        else:
            angularError += ssa(relativeAngle - relativeAnglePrevious)
        relativeAnglePrevious = relativeAngle
        x_tilde = np.array([rho - R_d, angularError])

        R_x2 = np.array([[np.cos(x_2), -np.sin(x_2)], [np.sin(x_2), np.cos(x_2)]])
        H = np.diag([1, rho])
        T = np.column_stack((np.linalg.solve(H, R_x2.T), [0, -1]))

        positionError = eta[:2] - p_d
        R_nb = Rzyx(0, 0, eta[2])
        sigma = x_tilde + Lambda @ e_I
        g_p = np.append(R_nb[:2, :2].T @ K_0 @ positionError, 0)
        tau_WOPC = -(K_d @ nu + T.T @ K_p @ sigma + g_p)

        if flag == 1:
            u_command = np.zeros(6)
            u_command[0] = tau_WOPC[2] / B[2, 0]
            u_command[4:6] = tau_WOPC[0] / (B[0, 4] + B[0, 5])
        else:
            u_command = B.T @ np.linalg.solve(B @ B.T, tau_WOPC)

        n = np.sign(u_command) * np.sqrt(np.abs(u_command))
        tau = B @ u_command

        w_body = R_nb.T @ w_n
        nu_dot = np.linalg.solve(M, tau + w_body - D @ nu)
        p_0dot = R_nb[:2, :2] @ R_x2 @ H @ Lambda @ x_tilde - k_0 * positionError

        for name, value in (
            ("nu", nu),
            ("eta", eta),
            ("p0", p_0),
            ("positionError", positionError),
            ("xError", x_tilde),
            ("integralError", e_I),
            ("sigma", sigma),
            ("n", n),
            ("nCommand", n),
            ("tauControl", tau),
            ("tauDisturbance", w_body),
        ):
            log[name][i] = value

        nu = nu + h * nu_dot  # forward Euler
        eta = eta + h * R_nb @ nu  # backward Euler
        e_I = e_I + h * x_tilde
        p_0 = p_0 + h * p_0dot

    return {
        "flag": flag,
        "R_d": R_d,
        "p_d": p_d,
        "M": M,
        "D": D,
        "loadNED": w_n,
        "headingEquilibrium": np.arctan2(-w_n[1], -w_n[0]),
        "Kp": K_p,
        "Ki": K_i,
        "Kd": K_d,
        "Lambda": Lambda,
        "k0": k_0,
        "K0": K_0,
        "time": t,
        **log,
    }


Array = NDArray[np.float64]

_TIME = "Time (s)"


def plotExMovingMass(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Plot the pitch angle and the moving mass of ``exMovingMass``."""
    t, xmax = data["t"], data["xmax"]
    with figures(basename, display) as new:
        figure = new(1, "Moving-mass pitch control", (9, 9))
        axes = panel(
            figure,
            3,
            1,
            1,
            xlabel=_TIME,
            ylabel=r"$\theta$ (deg)",
            title="Desired and actual pitch angles",
        )
        axes.plot(t, np.rad2deg(data["theta"]), "-.", color=BLACK, label=r"$\theta$")
        axes.plot(t, np.rad2deg(data["theta_d"]), color=BLACK, label=r"$\theta_d$")
        axes.set(xlim=(0, t[-1]), ylim=(-40, 20))
        legend(axes)
        axes = panel(
            figure,
            3,
            1,
            2,
            xlabel=_TIME,
            ylabel="$x_p$ (m)",
            title="Moving-mass position",
        )
        axes.plot(t, data["xP"], "-.", color=BLACK, label="$x_p$")
        axes.plot(t, data["xPd"], color=BLACK, label="$x_{p,d}$")
        for sign, label in ((1, "$\\pm x_{max}$"), (-1, None)):
            limit = np.full(t.size, sign * xmax)
            axes.plot(t, limit, "--", color=BLACK, linewidth=1, label=label)
        axes.set(xlim=(0, t[-1]), ylim=(-0.4, 0.4))
        legend(axes)
        axes = panel(
            figure,
            3,
            1,
            3,
            xlabel=_TIME,
            ylabel="Force (N)",
            title="Moving-mass actuator force",
        )
        axes.plot(t, data["tau_p"], color=BLACK, label=r"$\tau_p$")
        axes.plot(t, data["tau_ca"], "-.", color=BLACK, label=r"$\tau_{ca}$")
        axes.set_xlim(0, t[-1])
        legend(axes)
    return new.figures


def plotExUSVgyrostab(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Plot roll, yaw and gimbal angle of ``exUSVgyrostab``, gyro off and on."""
    off, on = data["gyroOff"], data["gyroOn"]
    limit = np.rad2deg(data["gyro"]["alphaMax"])
    end = off["t"][-1]
    reduction = data["rollReductionPercent"]
    title = (
        f"Roll RMS reduction {reduction:.1f}% ({data['rmsStart']:g} to {end:g} s)"
        if np.isfinite(reduction)
        else "Roll RMS reduction unavailable"
    )
    with figures(basename, display) as new:
        figure = new(1, "Survey USV gyrostabilization", (10, 9))
        for row, (column, ylabel) in enumerate(((9, "Roll (deg)"), (11, "Yaw (deg)"))):
            axes = panel(figure, 3, 1, row + 1, ylabel=ylabel)
            for run, color, label in ((off, RED, "Gyro off"), (on, BLUE, "Gyro on")):
                angle = np.rad2deg(run["x"][:, column])
                axes.plot(run["t"], angle, color=color, label=label)
            axes.set_xlim(0, end)
            if row == 0:
                axes.set_title(title)
                legend(axes)
        axes = panel(figure, 3, 1, 3, xlabel=_TIME, ylabel="Gimbal (deg)")
        axes.plot(on["t"], np.rad2deg(on["x"][:, 12]), color=BLUE)
        axes.plot([0, end], [limit, limit], ":", color=BLACK)
        axes.plot([0, end], [-limit, -limit], ":", color=BLACK)
        axes.set_xlim(0, end)
    return new.figures


def _outlines(eta: Array, indices: Sequence[int]) -> None:
    """The ship shape of the script at the given samples, as (east, north)."""
    length, beam = 7, 1.5
    across = np.array([0, beam / 2, beam / 2, -beam / 2, -beam / 2, 0])
    along = np.array(
        [length / 2, length / 3.5, -length / 2, -length / 2, length / 3.5, length / 2]
    )
    angle, radius = np.arctan2(across, along), np.hypot(along, across)
    for i in indices:
        north, east, psi = eta[i]
        yield east + radius * np.sin(angle + psi), north + radius * np.cos(angle + psi)


def _equally_spaced(x: Array, y: Array, number: int) -> list[int]:
    """Indices of ``number`` samples at equal distances along a path."""
    length = np.concatenate(([0], np.cumsum(np.hypot(np.diff(x), np.diff(y)))))
    distances = np.linspace(0, length[-1], number)
    indices = [int(np.argmin(np.abs(length - d))) for d in distances]
    return list(dict.fromkeys(indices))  # unique, in the order found


def plotExWOPC(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Plot the weather-optimal positioning of ``exWOPC``.

    Figure 1 has the heading and the centre of the virtual circle, and figure 2
    the path with the ship, the load direction w and the circle.
    """
    t = data["time"] / 60  # minutes
    eta, p0 = data["eta"], data["p0"]
    north, east = eta[:, 0], eta[:, 1]
    with figures(basename, display) as new:
        figure = new(1, "Heading and circle centre", (9, 7))
        axes = panel(
            figure,
            2,
            1,
            1,
            xlabel="Time (min)",
            title="Weather-optimal heading (deg)",
        )
        axes.plot(
            t, np.rad2deg(eta[:, 2]), "-.", color=RED, label=r"Heading angle, $\psi$"
        )
        optimal = np.rad2deg(data["headingEquilibrium"])
        axes.plot(t[[0, -1]], [optimal, optimal], color=BLACK, label="Optimal heading")
        axes.legend(loc="best")
        axes = panel(
            figure,
            2,
            1,
            2,
            xlabel="Time (min)",
            title="Virtual-circle center coordinates (m)",
        )
        axes.plot(t, p0[:, 0], "-.", color=RED, label="$x_0$ (m)")
        axes.plot(t, p0[:, 1], color=BLUE, label="$y_0$ (m)")
        axes.legend(loc="best")

        figure = new(2, "Weather-optimal positioning", (11, 8))
        axes = panel(
            figure,
            1,
            1,
            1,
            xlabel="East (m)",
            ylabel="North (m)",
            title="Weather-optimal positioning response",
        )
        load = np.array([data["loadNED"][1], data["loadNED"][0]])
        start = np.array([70.0, 0.0])
        head = start + 15 * load / np.linalg.norm(load)
        back = 0.5 * (start - head) / 2.5
        c, s = np.cos(np.pi / 8), np.sin(np.pi / 8)
        barbs = [head + back @ np.array([[c, -s * k], [s * k, c]]) for k in (1, -1)]
        axes.fill(*np.array([head, *barbs]).T, color=BLACK)
        axes.plot(*np.column_stack((start, head)), color=BLACK, linewidth=2)
        axes.text(*((start + head) / 2 + [0, 5]), "w", fontsize=12)
        axes.plot(east[::3], north[::3], color=BLACK)

        theta = np.linspace(0, 628, 629) / 100  # MATLAB's 0:0.01:2*pi
        R_d, p_d = data["R_d"], data["p_d"]
        (circle,) = axes.plot(
            p_d[1] + R_d * np.sin(theta), p_d[0] + R_d * np.cos(theta), color=RED
        )
        ends = list(dict.fromkeys((0, t.size - 1)))
        between = [i for i in _equally_spaced(north, east, 20) if i not in ends]
        for outline in _outlines(eta, between):
            axes.plot(*outline, color=BLUE)
        for outline in _outlines(eta, ends):
            axes.fill(*outline, color=BLACK)

        centres = _equally_spaced(p0[:, 0], p0[:, 1], 6)
        centres = list(dict.fromkeys((*centres[:-1], t.size - 1)))
        for i in centres[1:]:
            axes.plot(
                p0[i, 1] + R_d * np.sin(theta),
                p0[i, 0] + R_d * np.cos(theta),
                color=RED,
                linewidth=1,
            )
        (track,) = axes.plot(p0[:, 1], p0[:, 0], "--", color=BLACK)
        axes.set_aspect("equal")
        axes.set(xlim=(-80, 140), ylim=(-80, 80))
        legend(
            axes,
            [circle, track],
            ["Virtual-circle snapshots", "Circle-center trajectory"],
        )
    return new.figures
