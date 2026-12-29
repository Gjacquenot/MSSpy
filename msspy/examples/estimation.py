"""Estimation examples: Kalman filters, observers and wave filters."""

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.linalg import block_diag, expm
from scipy.signal import cont2discrete, lfilter

from .._simulation import RandomSource, records, time_vector
from ..craft.usv import otter
from ..gnc.control import PIDnonlinearMIMO, headingAutopilot
from ..gnc.navigation import EKF_5states
from ..gnc.reference_models import refModel
from ..gnc.utils import sat
from ..library.kinematics import Rquat, Rzyx, euler2q, q2euler, quest6dof, ssa
from ..library.numerical_methods import invQR, rk4
from ..library.signal_filters import (
    highPassFilter,
    lowPassFilter,
    notchFilter,
    sawToothWave,
    waveFreqObserver,
)

Array = NDArray[np.float64]


def _generator(rng: RandomSource | None) -> RandomSource:
    return np.random.default_rng(1) if rng is None else rng


def exEKF(
    T_final: float = 100,
    f_s: float = 10,
    f_gnss: float = 1,
    *,
    rng: RandomSource | None = None,
) -> dict:
    """Extended Kalman filter for a system with quadratic damping and GNSS.

    Fields: ``time``, ``x``, ``x_hat``, ``P_hat`` (the two variances) and the
    measurements ``t_m``, ``y_m``.
    """
    if f_gnss > f_s:
        raise ValueError("The GNSS frequency must be at most f_s")
    rng = _generator(rng)
    h, h_gnss = 1 / f_s, 1 / f_gnss
    a, b, e = -1, 1, 1
    Qd, Rd = 1, 10
    x, x_prd, P_prd = np.zeros(2), np.zeros(2), np.eye(2)
    Cd = np.array([1.0, 0.0])
    E = np.array([0.0, e])

    data = records(time_vector(T_final, h), x=2, x_hat=2, P_hat=2)
    t_m, y_m = [], []
    nextGnssTime = 0.0
    for k, t in enumerate(data["time"]):
        u = 0.1 * np.sin(0.1 * t)
        w = 0.1 * rng.standard_normal()
        x_dot = np.array([x[1], a * x[1] * abs(x[1]) + b * u]) + E * w

        if t >= nextGnssTime - 1e-10:
            y = x[0] + 0.1 * rng.standard_normal()
            t_m.append(t)
            y_m.append(y)
            K = P_prd @ Cd / (Cd @ P_prd @ Cd + Rd)
            IKC = np.eye(2) - np.outer(K, Cd)
            x_hat = x_prd + K * (y - Cd @ x_prd)
            P_hat = IKC @ P_prd @ IKC.T + Rd * np.outer(K, K)
            nextGnssTime += h_gnss
        else:
            x_hat, P_hat = x_prd, P_prd

        data["x"][k], data["x_hat"][k] = x, x_hat
        data["P_hat"][k] = np.diag(P_hat)

        f_hat = np.array([x_hat[1], a * x_hat[1] * abs(x_hat[1]) + b * u])
        Ad = np.array([[1, h], [0, 1 + h * 2 * a * abs(x_hat[1])]])
        Ed = h * E
        x_prd = x_hat + h * f_hat
        P_prd = Ad @ P_hat @ Ad.T + Qd * np.outer(Ed, Ed)
        x = x + h * x_dot
    data["t_m"], data["y_m"] = np.array(t_m), np.array(y_m)
    return data


def exEKFparameterEstimation(N: int = 4000, *, rng: RandomSource | None = None) -> dict:
    """Extended Kalman filter that also estimates a damping coefficient.

    Fields: ``time``, ``x``, ``x_hat`` (state and coefficient), ``y_m`` and the
    true coefficient ``a``.
    """
    rng = _generator(rng)
    h, a, b = 0.05, -0.9, 1
    x, x_prd, P_prd = np.zeros(2), np.zeros(3), np.eye(3)
    Qd, Rd = np.diag([1.0, 0.1]), 10
    Cd = np.array([1.0, 0.0, 0.0])

    data = records(h * np.arange(N + 1), x=2, x_hat=3, y_m=1)
    for i, t in enumerate(data["time"]):
        u = 0.1 * np.sin(0.1 * t)
        w = 0.1 * rng.standard_normal()
        x_dot = np.array([x[1], a * x[1] * abs(x[1]) + b * u]) + np.array([0, w])
        y = x[0] + 0.1 * rng.standard_normal()

        K = P_prd @ Cd / (Cd @ P_prd @ Cd + Rd)
        IKC = np.eye(3) - np.outer(K, Cd)
        P_hat = IKC @ P_prd @ IKC.T + Rd * np.outer(K, K)
        x_hat = x_prd + K * (y - Cd @ x_prd)
        data["x"][i], data["x_hat"][i], data["y_m"][i] = x, x_hat, y

        v, a_hat = x_hat[1], x_hat[2]
        f_hat = np.array([v, a_hat * v * abs(v) + b * u, 0])
        Ad = np.eye(3) + h * np.array(
            [[0, 1, 0], [0, 2 * a_hat * abs(v), v * abs(v)], [0, 0, 0]]
        )
        Ed = h * np.array([[0, 0], [1, 0], [0, 1]])
        x_prd = x_hat + h * f_hat
        P_prd = Ad @ P_hat @ Ad.T + Ed @ Qd @ Ed.T
        x = x + h * x_dot
    data["a"] = a
    return data


def exKF(
    T_final: float = 100,
    f_s: float = 10,
    f_m: float = 1,
    *,
    rng: RandomSource | None = None,
) -> dict:
    """Kalman filter for the yaw angle with a slow compass.

    Fields: ``time``, ``x``, ``x_hat``, ``P_hat`` (the two variances) and the
    measurements ``t_m``, ``y_m``, which start with the initial prediction.
    """
    Z = f_s / f_m
    if Z % 1 != 0 or Z < 1:
        raise ValueError("f_s must be a multiple of f_m")
    rng = _generator(rng)
    h, h_m = 1 / f_s, 1 / f_m
    A = np.array([[0, 1], [0, -0.1]])
    B = np.array([0, 1])
    E = np.array([0, 1])
    C = np.array([1.0, 0.0])
    Ad, Bd, Ed = np.eye(2) + h * A, h * B, h * E
    x, x_prd = np.zeros(2), np.array([ssa(10), 0])
    P_prd = np.eye(2)
    Qd, Rd = 1, 10

    data = records(time_vector(T_final, h), x=2, x_hat=2, P_hat=2)
    t_m, y_m = [0.0], [x_prd[0]]
    for i, t in enumerate(data["time"]):
        u = 0.1 * np.sin(0.1 * t)
        w = 0.1 * rng.standard_normal()
        x_dot = A @ x + B * u + E * w
        if t % h_m == 0:  # as upstream, an exact comparison
            y = x[0] + 0.1 * rng.standard_normal()
            t_m.append(t)
            y_m.append(y)
            K = P_prd @ C / (C @ P_prd @ C + Rd)
            IKC = np.eye(2) - np.outer(K, C)
            P_hat = IKC @ P_prd @ IKC.T + Rd * np.outer(K, K)
            x_hat = x_prd + K * ssa(y - C @ x_prd)
        else:  # no measurement
            P_hat, x_hat = P_prd, x_prd
        data["x"][i], data["x_hat"][i] = x, x_hat
        data["P_hat"][i] = np.diag(P_hat)
        x_prd = Ad @ x_hat + Bd * u
        P_prd = Ad @ P_hat @ Ad.T + Qd * np.outer(Ed, Ed)
        x = x + h * x_dot
    data["t_m"], data["y_m"] = np.array(t_m), np.array(y_m)
    return data


def _wave_and_sawtooth(
    T_final: float, rng: RandomSource | None
) -> tuple[Array, Array, Array, float]:
    """A sawtooth motion plus waves: ``(t, u_LF, u, h)``."""
    h = 0.05
    t = time_vector(T_final, h)
    white_noise = rng.standard_normal(t.size)
    omega_0, lam, K_wave = 1.0, 0.1, 1
    # Tustin's method. Upstream spells it 'tutsin', which c2d does not accept.
    num, den, _ = cont2discrete(
        ([K_wave, 0], [1, 2 * omega_0 * lam, omega_0**2]), h, method="bilinear"
    )
    u_LF = sawToothWave(0.1 * t)
    return t, u_LF, u_LF + lfilter(num.ravel(), den, white_noise), h


def exINSwaveFilter(T_final: float = 140, *, rng: RandomSource | None = None) -> dict:
    """Compare notch and low-pass wave filters on an IMU position signal.

    Fields: ``time``, ``u_LF``, ``u`` (with waves), ``y_RK4``, ``y_IIR`` (notch
    filtered) and ``y_RK4_LP``, ``y_IIR_LP`` (also low-pass filtered).
    """
    t, u_LF, u, h = _wave_and_sawtooth(T_final, _generator(rng))
    w_0, zeta_notch, zeta_IIR = 0.8, 0.1, 0.5
    xf_RK4, xf_IIR = np.zeros(2), np.zeros(4)
    xf_lp1, xf_lp2 = 0.0, 0.0
    data = records(t, y_RK4=1, y_IIR=1, y_RK4_LP=1, y_IIR_LP=1)
    data["u_LF"], data["u"] = u_LF, u
    for k in range(t.size):
        xf_RK4, y = notchFilter(xf_RK4, u[k], w_0, zeta_notch, h, "RK4")
        data["y_RK4"][k] = y
        xf_lp1, data["y_RK4_LP"][k] = lowPassFilter(xf_lp1, y, 1.2 * w_0, h)
        xf_IIR, y = notchFilter(xf_IIR, u[k], w_0, zeta_IIR, h, "IIR")
        data["y_IIR"][k] = y
        xf_lp2, data["y_IIR_LP"][k] = lowPassFilter(xf_lp2, y, 1.2 * w_0, h)
    return data


def exWaveFreqObserver(
    T_final: float = 200, *, rng: RandomSource | None = None
) -> dict:
    """Estimate the wave encounter frequency.

    Fields: ``time``, ``u_LF``, ``u``, ``omega_e`` and the true frequency
    ``omega_0``.
    """
    t, u_LF, u, h = _wave_and_sawtooth(T_final, _generator(rng))
    K_f, w_f = 1, 4
    x, x_hp = np.array([0, 0, 0.5**2]), 0.0
    data = records(t, omega_e=1)
    data["u_LF"], data["u"] = u_LF, u
    for k in range(t.size):
        x_hp, y_obs = highPassFilter(x_hp, u[k], 0.3, h)
        x, data["omega_e"][k] = waveFreqObserver(x, y_obs, w_f, K_f, h)
    data["omega_0"] = 1.0
    return data


def _nomoto_ship(h: float) -> tuple:
    """The second-order Nomoto ship and wave model of the autopilot examples."""
    K, T1, T2, T3 = 0.185, 118, 7.8, 18.5
    w_0, lam, sigma = 1.2, 0.1, 0.5
    wave_gain = np.deg2rad(3)
    Aw = np.array([[0, 1], [-(w_0**2), -2 * lam * w_0]])
    Bw = np.array([0, wave_gain * 2 * lam * w_0 * sigma])
    Mw = expm(h * np.block([[Aw, Bw[:, None]], [np.zeros((1, 3))]]))
    wave = (Aw, Bw, Mw[:2, :2], Mw[:2, 2])

    As = np.array(
        [
            [0, 1, 0, 0],
            [0, 0, 1, 0],
            [0, -1 / (T1 * T2), -(T1 + T2) / (T1 * T2), K / (T1 * T2)],
            [0, 0, 0, 0],
        ]
    )
    Bs = np.array([0, 0, K * T3 / (T1 * T2), 1])
    Es = np.array([0, 0, K / (T1 * T2), 0])
    Ms = expm(h * np.block([[As, Bs[:, None], Es[:, None]], [np.zeros((2, 6))]]))
    ship = (Ms[:4, :4], Ms[:4, 4], Ms[:4, 5])
    return K, T1 + T2 - T3, w_0, lam, wave, ship


def exKalmanWavefilterAutopilot(
    T_final: float = 600,
    psi_ref: float = np.deg2rad(30),
    *,
    rng: RandomSource | None = None,
) -> dict:
    """PID heading autopilot with a Kalman filter for wave filtering.

    Fields: ``time``, ``psi``, ``r``, ``delta``, ``delta_c``, ``psi_w``, the
    measurement ``y``, the estimates ``psi_w_hat``, ``psi_hat``, ``r_hat``,
    ``b_hat``, the true rudder bias ``b_true`` and the command ``psi_ref``.
    """
    rng = _generator(rng)
    h = 0.1
    K, T, w_0, lam, (_, _, Adw, Bdw), (Ads, Bds, Eds) = _nomoto_ship(h)
    b_true = np.deg2rad(1.0)
    T_delta, delta_max, rate_max = 1, np.deg2rad(20), np.deg2rad(5)
    wn, zeta, wn_d, r_max = 0.2, 1.0, 0.05, np.deg2rad(1)
    M_nomoto = T / K

    A = np.array(
        [
            [0, 1, 0, 0, 0],
            [-(w_0**2), -2 * lam * w_0, 0, 0, 0],
            [0, 0, 0, 1, 0],
            [0, 0, 0, -1 / T, K / T],
            [0, 0, 0, 0, 0],
        ]
    )
    B = np.array([0, 0, 0, K / T, 0])
    C = np.array([0, 1, 1, 0, 0])
    PHI = expm(h * np.block([[A, B[:, None]], [np.zeros((1, 6))]]))
    Ad, Bd = PHI[:5, :5], PHI[:5, 5]
    Qc, Rc = np.diag([0, 100, 0, 1e-6, 0.01]), 1
    V = expm(h * np.block([[-A, Qc], [np.zeros((5, 5)), A.T]]))
    Qd = Ad @ V[:5, 5:]
    Qd = (Qd + Qd.T) / 2
    Rd = Rc / h

    autopilot = headingAutopilot()
    x_prd, P_prd = np.zeros(5), np.eye(5)
    xs, xw = np.zeros(4), np.zeros(2)  # [psi r r_dot delta], [xi_w psi_w]
    names = ("psi", "r", "delta", "delta_c", "psi_w", "y")
    names += ("psi_w_hat", "psi_hat", "r_hat", "b_hat")
    data = records(time_vector(T_final, h), **dict.fromkeys(names, 1))
    wave_noise = rng.standard_normal() / np.sqrt(h)
    for i in range(data["time"].size):
        psi, r, delta = xs[0], xs[1], xs[3]
        psi_w = xw[1]
        y = psi + psi_w

        Kf = P_prd @ C / (C @ P_prd @ C + Rd)
        x_hat = x_prd + Kf * ssa(y - C @ x_prd)
        IKC = np.eye(5) - np.outer(Kf, C)
        P_hat = IKC @ P_prd @ IKC.T + Rd * np.outer(Kf, Kf)  # Joseph form

        delta_c = autopilot(
            x_hat[2], x_hat[3], psi_ref, r_max, M_nomoto, wn, zeta, h, wn_d
        )
        delta_dot = sat((sat(delta_c, delta_max) - delta) / T_delta, rate_max)
        values = (psi, r, delta, delta_c, psi_w, y, *x_hat[1:])
        for name, value in zip(names, values, strict=True):
            data[name][i] = value

        x_prd = Ad @ x_hat + Bd * delta
        P_prd = Ad @ P_hat @ Ad.T + Qd
        P_prd = (P_prd + P_prd.T) / 2
        xs = Ads @ xs + Bds * delta_dot + Eds * b_true
        xw = Adw @ xw + Bdw * wave_noise
        wave_noise = rng.standard_normal() / np.sqrt(h)
    data["b_true"] = b_true
    data["psi_ref"] = psi_ref
    return data


def exPassiveWavefilterAutopilot(
    sensor_option: int = 1,
    T_final: float = 600,
    psi_ref: float = np.deg2rad(30),
    *,
    rng: RandomSource | None = None,
) -> dict:
    """PID heading autopilot with a passive observer and wave filter.

    ``sensor_option`` is 1 when only the yaw angle is measured and 2 when the
    yaw rate is measured too.

    Fields: ``time``, ``psi``, ``r``, ``delta``, ``delta_c``, ``psi_w``, the
    measurement ``y``, the estimates ``psi_w_hat``, ``psi_hat``, ``r_hat``,
    ``b_hat``, the true bias ``bias_true`` (rudder or gyro), the gyro
    measurement ``y_r`` (NaN without gyro), ``psi_ref`` and ``sensor_option``.
    """
    if sensor_option not in (1, 2):
        raise ValueError("sensor_option must be 1 or 2")
    rng = _generator(rng)
    h = 0.1
    K, T, w_0, lam, (Aw, Bw, Adw, Bdw), (Ads, Bds, Eds) = _nomoto_ship(h)
    b_gyro, b_true = np.deg2rad(0.05), np.deg2rad(1.0)
    T_delta, delta_max, rate_max = 1, np.deg2rad(20), np.deg2rad(5)
    wn, zeta, wn_d, r_max = 0.1, 0.5, 0.05, np.deg2rad(1)
    M_nomoto = T / K

    k = np.zeros(5)
    w_c = 1.3
    if sensor_option == 1:
        T_b, k3, k4 = 20000, 0.3, 23.2
        rate_model, bias_in_heading = [-1 / T, K / T], 0
        B = np.array([0, 0, 0, K / T, 0])
        k[3:] = (K / T) * k4, k3
    else:
        T_b, k3 = 10000, 0.02
        w_lp = 0.5  # bandwidth of each gyro low-pass stage
        rate_model, bias_in_heading = [-w_lp, 0], 1
        B = np.array([0, 0, 0, w_lp, 0])
        k[4] = k3
    k[:3] = -2 * w_c * (1 - lam) / w_0, 2 * w_0 * (1 - lam), w_c

    C = np.array([0, 1, 1, 0, 0])
    A_LF = np.array([[0, 1, bias_in_heading], [0, *rate_model], [0, 0, -1 / T_b]])
    A = block_diag(Aw, A_LF)
    PHI = expm(
        h * np.block([[A - np.outer(k, C), k[:, None], B[:, None]], [np.zeros((2, 7))]])
    )
    Ad, Bd = PHI[:5, :5], PHI[:5, 5:]

    autopilot = headingAutopilot()
    zeta_n = 0.01  # notch attenuation at w_0
    xf, xf_lp = np.zeros(2), 0.0
    x_hat = np.zeros(5)
    xs, xw = np.zeros(4), np.zeros(2)
    names = ("psi", "r", "delta", "delta_c", "psi_w", "y")
    names += ("psi_w_hat", "psi_hat", "r_hat", "b_hat", "bias_true", "y_r")
    data = records(time_vector(T_final, h), **dict.fromkeys(names, 1))
    wave_noise = rng.standard_normal() / np.sqrt(h)
    for i in range(data["time"].size):
        psi, r, delta = xs[0], xs[1], xs[3]
        psi_w = xw[1]
        y = psi + psi_w
        e = ssa(y - C @ x_hat)

        if sensor_option == 1:  # yaw rate from the compass and the rudder
            r_hat, b_hat = x_hat[3], x_hat[4]
            bias_true, y_r, u_obs = b_true, np.nan, delta
        else:  # filtered gyro measurement with bias correction
            r_w = Aw[1] @ xw + Bw[1] * wave_noise
            y_r = r + r_w - b_gyro
            b_hat = x_hat[4]
            r_hat = x_hat[3] + b_hat
            bias_true = b_gyro
            xf, u_obs = notchFilter(xf, y_r, w_0, zeta_n, h, "RK4")
            xf_lp, u_obs = lowPassFilter(xf_lp, u_obs, w_lp, h)

        delta_c = autopilot(
            x_hat[2], r_hat, psi_ref, r_max, M_nomoto, wn, zeta, h, wn_d
        )
        delta_dot = sat((sat(delta_c, delta_max) - delta) / T_delta, rate_max)
        values = (psi, r, delta, delta_c, psi_w, y, x_hat[1], x_hat[2])
        values += (r_hat, b_hat, bias_true, y_r)
        for name, value in zip(names, values, strict=True):
            data[name][i] = value

        x_hat = Ad @ x_hat + Bd @ np.array([C @ x_hat + e, u_obs], dtype=float)
        xs = Ads @ xs + Bds * delta_dot + Eds * b_true
        xw = Adw @ xw + Bdw * wave_noise
        wave_noise = rng.standard_normal() / np.sqrt(h)
    data["psi_ref"] = psi_ref
    data["sensor_option"] = sensor_option
    return data


def exPassiveWavefilterDP(
    T_final: float = 1200, t_step: float = 30, *, rng: RandomSource | None = None
) -> dict:
    """Dynamic positioning of CyberShip II at full scale with a passive observer.

    The setpoint is applied at ``t_step``. Fields (3 columns each: north, east,
    heading): ``time``, ``eta``, ``nu``, the wave motion ``eta_w``, the
    measurement ``y``, ``eta_hat``, ``nu_hat``, ``eta_w_hat``, the load estimate
    ``b_hat``, ``tau``, ``tau_command`` and ``eta_command``; also the true loads
    ``b_true``, the setpoint ``eta_ref`` and the ship length ``L_full`` (m).
    """
    rng = _generator(rng)
    scale = 70
    h = 0.1
    eta_ref = np.array([0, 0, np.deg2rad(10)])
    b_true = np.array([30e3, -15e3, 50e3])
    M_model = np.array([[25.8, 0, 0], [0, 33.8, 1.0115], [0, 1.0115, 2.76]])
    D_model = np.array([[2, 0, 0], [0, 7, 0.1], [0, 0.1, 0.5]])
    G = np.diag([1, 1, scale])
    M = scale**3 * G @ M_model @ G
    D = scale**2.5 * G @ D_model @ G
    tau_max = np.array([scale**3, scale**3, scale**4]) * [2, 1.5, 1.5]
    wn, zeta, T_f = 0.05, 0.9, 10

    w_0, lam, sigma = 0.8, 0.1, 0.5
    wave_gain = np.array([2, 2, np.deg2rad(3)])
    I3, Z3 = np.eye(3), np.zeros((3, 3))
    Aw = np.block([[Z3, I3], [-(w_0**2) * I3, -2 * lam * w_0 * I3]])
    Bw = np.concatenate((np.zeros(3), 2 * lam * w_0 * sigma * wave_gain))
    Cw = np.hstack((Z3, I3))
    PHI = expm(h * np.block([[Aw, Bw[:, None]], [np.zeros((1, 7))]]))
    Adw, Bdw = PHI[:6, :6], PHI[:6, 6]

    T_b = 10000 * I3
    w_c, zeta_n = 1.3 * w_0, 1
    K1 = np.vstack(
        (-2 * (zeta_n - lam) * (w_c / w_0) * I3, 2 * w_0 * (zeta_n - lam) * I3)
    )
    K2 = w_c * I3
    w_v = 0.05  # low-frequency velocity correction bandwidth
    K4 = w_c * w_v * np.diag(np.diag(M))
    K3 = 0.01 * K4

    def vesselDynamics(x: Array, tau: Array, y: Array) -> Array:
        eta, nu = x[:3], x[3:6]
        xi_hat, eta_hat, b_hat, nu_hat = x[6:12], x[12:15], x[15:18], x[18:21]
        R = Rzyx(0, 0, eta[2])  # the actual heading (plant only)
        R_y = Rzyx(0, 0, y[2])  # the measured heading (observer)
        e = y - eta_hat - Cw @ xi_hat
        e[2] = ssa(e[2])
        return np.concatenate(
            (
                R @ nu,
                np.linalg.solve(M, -D @ nu + tau + R.T @ b_true),
                Aw @ xi_hat + K1 @ e,
                R_y @ nu_hat + K2 @ e,
                -np.linalg.solve(T_b, b_hat) + K3 @ e,
                np.linalg.solve(M, -D @ nu_hat + R_y.T @ b_hat + tau + R_y.T @ K4 @ e),
            )
        )

    controller = PIDnonlinearMIMO()
    x, xw = np.zeros(21), np.zeros(6)
    names = ("eta", "nu", "eta_w", "y", "eta_hat", "nu_hat", "eta_w_hat")
    names += ("b_hat", "tau", "tau_command", "eta_command")
    data = records(time_vector(T_final, h), **dict.fromkeys(names, 3))
    for i, t in enumerate(data["time"]):
        eta, nu = x[:3], x[3:6]
        xi_hat, eta_hat, b_hat, nu_hat = x[6:12], x[12:15], x[15:18], x[18:21]
        eta_w = Cw @ xw
        y = eta + eta_w  # GNSS positions and compass heading

        eta_command = eta_ref * (t >= t_step)
        tau_command = controller(eta_hat, nu_hat, eta_command, M, wn, zeta, T_f, h)
        tau = sat(tau_command, tau_max)
        values = (eta, nu, eta_w, y, eta_hat, nu_hat, Cw @ xi_hat)
        values += (b_hat, tau, tau_command, eta_command)
        for name, value in zip(names, values, strict=True):
            data[name][i] = value

        x = rk4(vesselDynamics, h, x, tau, y)
        xw = Adw @ xw + Bdw * rng.standard_normal() / np.sqrt(h)
    data.update(b_true=b_true, eta_ref=eta_ref, L_full=scale * 1.255)
    return data


def exPassiveObs() -> dict:
    """Bode data of the passive observer for dynamic positioning.

    Fields: the frequencies ``w``, the responses ``H`` (surge, sway, yaw by row,
    complex) from the measurement to the estimation error, the wave spectrum
    ``wave``, and the gains ``K1``, ``K2``, ``K3``, ``K4``.
    """
    lam, wo, wc = 0.1, 0.8976, 1.5
    T = 1000 * np.eye(3)
    K1 = np.vstack(
        (-2 * (1 - lam) * (wc / wo) * np.eye(3), 2 * wo * (1 - lam) * np.eye(3))
    )
    K2 = np.diag([wc, wc, wc])
    K4 = np.diag([0.1, 0.1, 0.01])
    K3 = 0.1 * K4

    w = np.logspace(-4, 1.5, 100)
    s = 1j * w
    notch = [1, 2 * lam * wo, wo**2]
    H = np.zeros((3, w.size), dtype=complex)
    for i in range(3):
        den = [
            1,
            K1[i + 3, i] + K2[i, i] + 2 * lam * wo,
            wo**2 + 2 * lam * wo * K2[i, i] - K1[i, i] * wo**2,
            wo**2 * K2[i, i],
        ]
        h0 = np.polyval(notch, s) / np.polyval(den, s)
        num = K4[i, i] * np.array([1, 1 / T[i, i] + K3[i, i] / K4[i, i]])
        H[i] = h0 * np.polyval(num, s) / np.polyval([1, 1 / T[i, i]], s)
    wave = np.polyval([wo**2, 0], s) / np.polyval(notch, s)
    return {"w": w, "H": H, "wave": wave, "K1": K1, "K2": K2, "K3": K3, "K4": K4}


def exOtterEKF(T_final: float = 100) -> dict:
    """Course autopilot of the Otter USV with a 5-state extended Kalman filter.

    Fields: ``time``, ``x`` (see ``otter``), ``x_prd`` (north, east, speed,
    course, course rate), the propeller speeds ``n``, and the true speed and
    course over ground ``U_g``, ``chi`` (NaN at zero speed).

    As upstream, the course command is 0 only from 40 s: the branch for 20 to
    30 s is never reached.
    """
    h = 1 / 50
    Z = 5  # GNSS at 10 Hz
    x = np.zeros(12)
    Qd = 1e6 * np.eye(2)
    Rd = np.eye(2)
    x_prd = np.zeros(5)

    vehicle = otter()
    _, _, M, B_prop, _, _ = vehicle()
    k_pos, k_neg = 0.02216 / 2, 0.01289 / 2
    B_thrust_inv = invQR(B_prop / k_pos)
    T = 1
    K = T / M[5, 5]
    wn, zeta = 0.85, 1.2
    Kp = M[5, 5] * wn**2
    Td = M[5, 5] * (2 * zeta * wn - 1 / T) / Kp
    Ti = 10 / wn
    e_chi = 0.0
    wn_d, zeta_d, r_max = 0.3, 1.0, np.deg2rad(10)
    chi_d, omega_d, a_d = 0.0, 0.0, 0.0
    Tn = 0.1
    n = np.zeros(2)
    mp, rp = 25, [0.05, 0, -0.35]
    V_c, beta_c = 0, np.deg2rad(30)

    ekf = EKF_5states()
    data = records(time_vector(T_final, h), x=12, x_prd=5, n=2)
    for i, t in enumerate(data["time"]):
        x_N, y_E = x[6], x[7]
        if t < 40:
            chi_ref, tau_X = np.deg2rad(20), 8.5
        else:
            chi_ref, tau_X = 0.0, 2.8  # low speed shows the limits of COG

        course_error = ssa(x_prd[3] - chi_d)
        tau_N = (
            (T / K) * a_d
            + (1 / K) * omega_d
            - Kp * (course_error + Td * (x_prd[4] - omega_d) + (1 / Ti) * e_chi)
        )
        thrust_c = B_thrust_inv @ np.array([tau_X, tau_N])
        n_c = np.where(
            thrust_c >= 0,
            np.sqrt(np.abs(thrust_c) / k_pos),
            -np.sqrt(np.abs(thrust_c) / k_neg),
        )
        chi_d, omega_d, a_d = refModel(
            chi_d, omega_d, a_d, chi_ref, r_max, zeta_d, wn_d, h, True
        )
        data["x"][i], data["x_prd"][i], data["n"][i] = x, x_prd, n

        x = rk4(lambda s, n=n: vehicle(s, n, mp, rp, V_c, beta_c)[0], h, x)
        e_chi += h * course_error
        n = n - h / Tn * (n - n_c)
        x_prd = ekf(x_N, y_E, h, Z, "NED", Qd, Rd)

    velocity = np.array([Rzyx(*e[9:12]) @ e[:3] for e in data["x"]])
    data["U_g"] = np.hypot(velocity[:, 0], velocity[:, 1])
    chi = np.arctan2(velocity[:, 1], velocity[:, 0])
    data["chi"] = np.where(data["U_g"] == 0, np.nan, chi)
    return data


def exQuest(
    rcg: ArrayLike = (2.5, 3.0, 0.1),
    phi: float = np.deg2rad(10),
    theta: float = np.deg2rad(5),
    psi: float = np.deg2rad(134),
) -> dict:
    """Position and attitude from three camera markers with QUEST.

    Fields: the measurements ``y1``, ``y2``, ``y3`` and the estimates
    ``rcg_quest``, ``phi_quest``, ``theta_quest``, ``psi_quest``.
    """
    mb1 = np.array([0.69, 0, -0.15])
    mb2 = np.array([0.42, 0, -0.51])
    mb3 = np.array([-0.38, 0, -0.18])
    rcamera = np.array([2.11, -0.48, 1.89])
    R = Rquat(euler2q(phi, theta, psi))
    y1, y2, y3 = (
        np.asarray(rcg, dtype=float) - rcamera + R @ mb for mb in (mb1, mb2, mb3)
    )
    eta, q, _ = quest6dof(
        np.concatenate((y1, y2, y3)), np.concatenate((mb1, mb2, mb3)), rcamera
    )
    phi_quest, theta_quest, psi_quest = q2euler(q)
    return {
        "y1": y1,
        "y2": y2,
        "y3": y3,
        "rcg_quest": eta[:3],
        "phi_quest": phi_quest,
        "theta_quest": theta_quest,
        "psi_quest": psi_quest,
    }
