"""Estimation examples: Kalman filters, observers and wave filters."""

from collections.abc import Mapping
from pathlib import Path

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
from ..library.plotting import (
    BLACK,
    BLUE,
    GREEN,
    RED,
    Figure,
    Figures,
    figures,
    legend,
    panel,
)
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


def exINS_AHRS() -> dict:
    """Replaced by ``SIMaidedINSeuler``, which this example only names.

    Return the ``message`` that the MATLAB script prints. The simulation is in
    ``msspy.ins.sim``. For an INS aided by an AHRS, run it with
    ``attitudeMethod="ahrs"``.

    MATLAB documentation
    --------------------
    From ``mssExamples/exINS_AHRS.m``:

    disp('exINS_AHRS.m has been replaced by SIMaidedINSeuler')
    """
    return {"message": "exINS_AHRS.m has been replaced by SIMaidedINSeuler"}


def exINS_Euler() -> dict:
    """Replaced by ``SIMaidedINSeuler``, which this example only names.

    Return the ``message`` that the MATLAB script prints. The simulation is in
    ``msspy.ins.sim``. Its defaults are an INS aided by position and compass
    measurements.

    MATLAB documentation
    --------------------
    From ``mssExamples/exINS_Euler.m``:

    disp('exINS_Euler.m has been replaced by SIMaidedINSeuler')
    """
    return {"message": "exINS_Euler.m has been replaced by SIMaidedINSeuler"}


def exINS_MEKF() -> dict:
    """Replaced by ``SIMaidedINSquat``, which this example only names.

    Return the ``message`` that the MATLAB script prints. The simulation is in
    ``msspy.ins.sim``. Its defaults are an INS aided by position and magnetometer
    measurements.

    MATLAB documentation
    --------------------
    From ``mssExamples/exINS_MEKF.m``:

    disp('exINS_MEKF.m has been replaced by SIMaidedINSquat.m')
    """
    return {"message": "exINS_MEKF.m has been replaced by SIMaidedINSquat.m"}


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

    MATLAB documentation
    --------------------
    From ``mssExamples/exEKF.m``:

    This script simulates a discrete-time Extended Kalman filter (EKF), which
    demonstrates how the predictor-corrector representation can be applied to
    the nonlinear model:

      dx1/dt = x2
      dx2/dt = a * x2 * abs(x2) + b * u + white noise
           y = x1 + white noise

    GNSS measurements are available at f_gnss [Hz], whereas the EKF predictor
    is propagated at the sampling frequency f_s [Hz]. The measurement update
    is applied only when a GNSS sample is available.

    Original author: Thor I. Fossen
    Date:      2018-10-17
    Revisions:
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

    MATLAB documentation
    --------------------
    From ``mssExamples/exEKFparameterEstimation.m``:

    This script simulates a discrete-time extended Kalman
    filter (EKF) implementation demonstrating how the "predictor-corrector
    representation" can be used to estimate unknown states and parameters
    in the nonlinear model:

      x1_dot = x2
      x2_dot = a * x2 * abs(x2) + b * u + white noise
      a_dot  = white noise
           y = x1 + white noise

    where x3 = a is an unknown parameter.

    Original author: Thor I. Fossen
    Date:      14 July 2021
    Revisions:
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

    MATLAB documentation
    --------------------
    From ``mssExamples/exKF.m``:

    Discrete-time Kalman filter (KF) implementation demonstrating
    how the "predictor-corrector representation" can be applied to a
    linear model:

     x_dot = A * x + B * u + E * w
         y = C * x + v

      x_k+1 = Ad * x_k + Bd * u_k + Ed * w_k
        y_k = Cd * x_k + v_k

    Ad = I + h * A, Bd = h * B, Cd = C and Ed = h * E (h = sampling time).

    The case study is a ship model in yaw with a heading angle measured at frequency
    f_m [Hz], which can be chosen smaller or equal to the sampling frequency
    f_s [Hz]. The ratio between the frequencies must be a non-negative integer:

        Integer:  Z = f_s/f_m >= 1

    Original author: Thor I. Fossen
    Date:      17 Oct 2018
    Revisions: 28 Feb 2020, minor updates of notation
               29 Mar 2020, added ssa() and new logic for no measurements
               8 Dec 2021,  map initial yaw angle to [-pi, pi)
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

    MATLAB documentation
    --------------------
    From ``mssExamples/exINSwaveFilter.m``:

    This script demonstrates the application of wave filtering techniques
    for Inertial Navigation System (INS) measurements. It simulates a
    position signal composed of a low-frequency (LF) component and a
    wave-frequency (WF) component generated by colored noise. Two filtering
    approaches are compared:

      1. A Runge-Kutta 4th-order (RK4)-based notch filter.
      2. An Infinite Impulse Response (IIR)-based notch filter.

    Additionally, a low-pass (LP) filter is applied after the notch filter
    to further smooth the output.

    The script generates:
    - A test signal containing both LF and WF components.
    - Filtering results for both RK4 and IIR notch filters.
    - Results with an additional LP filter for further noise attenuation.
    - A comparative visualization of the filtering performance.

    Original author: Thor I. Fossen
    Date: 2025-03-03
    Revisions:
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

    MATLAB documentation
    --------------------
    From ``mssExamples/exWaveFreqObserver.m``:

    This script demonstrates the implementation of a nonlinear wave frequency
    observer for estimating the wave encounter frequency from an INS-measured
    position or orientation signal. The method is based on the nonlinear observer:

    Reference:
      D. J. Belleter, R. Galeazzi and T. I. Fossen (2015). Experimental Verification
      of a Globally Exponentially Stable Nonlinear Wave Encounter Frequency
      Estimator. Ocean Engineering 97(15), 48-56.

    The observer consists of:
      1. A high-pass filter to remove low-frequency components.
      2. A nonlinear observer to estimate the wave encounter frequency.

    The test signal is a combination of a low-frequency sawtooth wave
    and a wave-frequency component simulated with white noise.

    Original author: Thor I. Fossen
    Date: 2025-03-03
    Revisions:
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

    MATLAB documentation
    --------------------
    From ``mssExamples/exKalmanWavefilterAutopilot.m``:

    Discrete-time Kalman wave filtering and PID heading control of the Mariner
    class container ship. The compass measures LF heading + WF heading.
    A five-state Kalman filter separates these components before feedback to
    the MSS headingAutopilot.

    The second-order Nomoto model is

      r(s)/delta(s) = K * (1 + T3*s) / ((1 + T1*s)*(1 + T2*s))

    The filter uses T = T1+T2-T3 and x_hat = [xi_w psi_w psi r b]', where
    xi_w is the wave oscillator state and b is an equivalent rudder bias
    modeled as a random walk (b_dot = w_b), with rudder input delta + b:

      x[k+1] = Ad*x[k] + Bd*delta[k] + w[k]
      y[k]   = C*x[k] + v[k]

    This example calls headingAutopilot with its internal reference model and
    PID tuning. No separate refModel call is needed. Its reference
    bandwidth is set independently using the optional wn_d input. A constant
    1 deg equivalent rudder bias is added to test disturbance estimation.

    Reference:
      Fossen, T. I. (2027). Handbook of Marine Craft Hydrodynamics and Motion
      Control, 3rd ed., John Wiley & Sons Ltd., Chichester, UK.

    Original author: Thor I. Fossen
    Date:      2026-10-25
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

    MATLAB documentation
    --------------------
    From ``mssExamples/exPassiveWavefilterAutopilot.m``:

    Passive wave filtering and PID heading control of the Mariner-class cargo ship.
    Select the measured motion signals in the popup window:

      'Yaw angle only': Estimate LF heading, yaw rate and rudder bias.
             Measured rudder angle is a known input to the Nomoto model.
      'Yaw angle and yaw rate': Correct gyro bias, then filter
         the measured yaw rate. No Nomoto model is needed by this observer.

    Both observers use e = ssa(y - psi_hat - psi_w_hat) and

      xi_w_hat_dot  = psi_w_hat + k1(1)*e
      psi_w_hat_dot = -w_0^2*xi_w_hat - 2*lambda*w_0*psi_w_hat + k1(2)*e
      psi_hat_dot   = r_hat + k2*e

    Yaw angle only: r_hat_dot = (-r_hat + K*(delta + b_hat + k4*e))/T,
               b_hat_dot = -b_hat/T_b + k3*e.
               Positive rudder bias adds to the rudder input, as in the book.
    Yaw angle and yaw rate: b_hat_dot = -b_hat/T_b + k3*e; b_hat is rate-gyro bias
    (rad/s).
               r_hat = LPF(notchFilter(y_r)) + b_hat,
               LPF(s) = (w_lp/(s + w_lp))^2 (two first-order stages).
    Both passive observers retain the bias decay term required by the design.
    Finite T_b allows a residual bias error for a constant disturbance.

    Linear observer dynamics are discretized with expm and held measurements.
    The gyro notch uses notchFilter(...,'RK4'), matching the transfer
    function (s^2 + 2*zeta_n*w_0*s + w_0^2)/(s^2 + 2*w_0*s + w_0^2).
    Uses base MATLAB and MSS headingAutopilot, ssa, sat, notchFilter and lowPassFilter.
    The ship, waves and PID reference model follow exKalmanWavefilterAutopilot.m.

    Reference:
      Fossen, T. I. (2027). Handbook of Marine Craft Hydrodynamics and Motion
      Control, 3rd ed., John Wiley & Sons Ltd., Chichester, UK.

    Original author: Thor I. Fossen
    Date:      2026-10-25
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

    MATLAB documentation
    --------------------
    From ``mssExamples/exPassiveWavefilterDP.m``:

    Passive wave filtering and nonlinear MIMO PID control for dynamic positioning.
    Full-scale 3-DOF vessel using Froude-scaled CyberShip II mass and damping.
    GNSS positions and compass heading contain LF motion + WF motion:

      y = eta + eta_w,    eta = [north east psi]',    nu = [u v r]'.

    The 15-state passive observer follows Chapter 13 (Fossen, 2027):

      xi_hat_dot  = Aw*xi_hat + K1*e
      eta_hat_dot = R*nu_hat + K2*e
      b_hat_dot   = -inv(T_b)*b_hat + K3*e
      M*nu_hat_dot = -D*nu_hat + R'*b_hat + tau + R'*K4*e

    Here e = y - eta_hat - Cw*xi_hat, with only e(3) wrapped by ssa.
    R is evaluated using the measured heading.
    The environmental bias b is a force/moment vector in NED, not a rudder bias.
    The controller uses estimated LF position, heading and body-fixed velocity.

    PIDnonlinearMIMO uses diagonal pole-placement gains and an internal
    reference filter. A 10 deg heading command is applied at 30 s, while
    north and east positions are held at zero. Constant environmental loads
    demonstrate bias estimation during the 600 s simulation.
    Passive observer gains satisfy 1/T_b << K3/K4 < w_0 < w_c in each DOF.
    Only base MATLAB and MSS PIDnonlinearMIMO, sat, ssa, Rzyx and rk4 are used.

    All simulation inputs, states, observer gains and time are in full-scale SI
    units. CyberShip II's mass and damping matrices are converted once using
    a 1:70 length ratio: a 1.255 m model represents an 87.85 m ship. With
    G = diag([1 1 scale_ratio]) and rho_ratio = rho_full/rho_model:
      M = rho_ratio*scale_ratio^3 * G*M_model*G
      D = rho_ratio*scale_ratio^(5/2) * G*D_model*G
    Thus mass, sway-yaw coupling and yaw inertia scale as s^3, s^4 and s^5;
    linear damping terms scale as s^(5/2), s^(7/2) and s^(9/2).
    simdata contains full-scale SI data; plots convert angles to deg and loads
    to kN/kNm. There is no additional time or motion scaling in the plots.

    References:
      Fossen, T. I. (2027). Handbook of Marine Craft Hydrodynamics and Motion
         Control, 3rd ed., John Wiley & Sons Ltd., Chichester, UK.
      Ihle, I.-A. F., Skjetne, R. and Fossen, T. I. (2004). Nonlinear Formation
         Control of Marine Craft with Experimental Results. IEEE Conference on
         Decision and Control (CDC), Sec. III-A: CyberShip II is a 1:70 scale
         offshore supply vessel, with model length 1.255 m.

    Original author: Thor I. Fossen
    Date:      2026-10-25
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

    MATLAB documentation
    --------------------
    From ``mssExamples/exPassiveObs.m``:

    The script plots the loop transfer function of the passive observer in
    for dynamic positioning.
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

    MATLAB documentation
    --------------------
    From ``mssExamples/exOtterEKF.m``:

    exOtterEKF Five-state EKF and PID course control for the Otter USV.
    This script simulates the Maritime Robotics Otter Uncrewed Surface
    Vehicle (USV), which is controlled by two propellers. SOG, COG, and
    course rate are estimated using an EKF, and the course autopilot is
    utilizing a PID pole-placement algorithm.
    This example uses the MSS-Capytaine otter.m model.
    The thrust schedule gives transit near 0.5 m/s and a low-speed phase
    near 0.2 m/s to illustrate the limits of course estimation and control.
    Use SIMotter for path following and optional wave excitation.

    NOTE that the estimates of SOG and COG start to oscillate when the USV
    speed is smaller than or close to 0.2 m/s. In this case, the course angle is
    not well-defined nor observable by the EKF.

    Original author: Thor I. Fossen
    Date:      2019-07-18
    Revisions:
      2026-11-01 - Use the MSS-Capytaine Otter model.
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

    MATLAB documentation
    --------------------
    From ``mssExamples/exQuest.m``:

    6-DOF position/attitude vector from camera measurements using the QUEST
    (QUaternion ESTimator) algorithm. The QUEST algorithm is a widely used
    method for attitude determination, particularly for spacecraft. It
    estimates the orientation of a body with respect to an inertial frame
    of reference using vector observations and the quaternion representation
    of rotations. The algorithm is particularly efficient and robust, making
    it a preferred choice for real-time applications; see quest6dof.m and
    quest.m.

    References:
      Shuster, M. D., Oh, S. D., 1981, Three-axis attitude determination
      from vector observations, Journal of Guidance, Dynamics and Control
      JGC-4(1):70-77.

    Original author: Thor I. Fossen and K. P. Lindegaard
    Date:      5 August 2001
    Revisions:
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


Array = NDArray[np.float64]

_TIME = "Time (s)"
_SILVER = "#b3b3b3"  # MATLAB's [0.7 0.7 0.7]


def plotExEKF(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Plot the output of ``exEKF``: position and velocity with their estimates.

    With ``basename``, figure ``n`` is saved at 300 dpi as
    ``<basename>_fig<n>.png``. ``display`` shows the figures. Return the
    figures by their MATLAB figure number. All the plot functions of the
    package take the same arguments and return the same.
    """
    t, x, x_hat = data["time"], data["x"], data["x_hat"]
    t_m, y_m = data["t_m"], data["y_m"]
    f_s, f_gnss = (f"{1 / np.median(np.diff(v)):g}" for v in (t, t_m))
    with figures(basename, display) as new:
        figure = new(1, "Extended Kalman filter", (9, 7))
        axes = panel(figure, 2, 1, 1, xlabel=_TIME, title="Position $x_1$")
        axes.plot(t_m, y_m, "x", color=BLUE, label=f"Measurement at {f_gnss} Hz")
        axes.plot(t, x_hat[:, 0], color=RED, label=f"Estimate at {f_s} Hz")
        axes.legend(loc="upper left")
        axes = panel(figure, 2, 1, 2, xlabel=_TIME, title="Velocity $x_2$")
        axes.plot(t, x[:, 1], color=BLUE, label=f"True velocity at {f_s} Hz")
        axes.plot(t, x_hat[:, 1], color=RED, label=f"Estimate at {f_s} Hz")
        legend(axes)
    return new.figures


def plotExEKFparameterEstimation(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Plot the states and the estimated parameter of the EKF."""
    t, x, x_hat, a = data["time"], data["x"], data["x_hat"], data["a"]
    with figures(basename, display) as new:
        figure = new(1, "EKF parameter estimation", (9, 8))
        for row, (args, labels, title) in enumerate(
            (
                (
                    (t, data["y_m"], x_hat[:, 0]),
                    ("Measurement $y = x_1$", r"Estimate $\hat{x}_1$"),
                    "Position $x_1$",
                ),
                (
                    (t, x[:, 1], x_hat[:, 1]),
                    ("True velocity $x_2$", r"Estimate $\hat{x}_2$"),
                    "Velocity $x_2$",
                ),
                (
                    (t[[0, -1]], [a, a], x_hat[:, 2]),
                    ("True parameter $a$", r"Estimate $\hat{x}_3$"),
                    "Parameter $a$",
                ),
            )
        ):
            time, true, estimate = args
            axes = panel(figure, 3, 1, row + 1, xlabel=_TIME, title=title)
            axes.plot(time, true, color=BLUE, label=labels[0])
            axes.plot(t, estimate, color=RED, label=labels[1])
            legend(axes)
    return new.figures


def plotExKF(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Plot the yaw angle and yaw rate of ``exKF`` with their estimates."""
    t, x, x_hat = data["time"], data["x"], data["x_hat"]
    t_m, y_m = data["t_m"], data["y_m"]
    f_s, f_m = (f"{1 / np.median(np.diff(v)):g}" for v in (t, t_m))
    with figures(basename, display) as new:
        figure = new(1, "Kalman filter", (9, 7))
        axes = panel(figure, 2, 1, 1, xlabel=_TIME, title="Yaw angle $x_1$")
        axes.plot(t_m, y_m, "x", color=BLUE, label=f"Measurement at {f_m} Hz")
        axes.plot(t, x_hat[:, 0], color=RED, label=f"Estimate at {f_s} Hz")
        axes.legend(loc="upper left")
        axes = panel(figure, 2, 1, 2, xlabel=_TIME, title="Yaw rate $x_2$")
        axes.plot(t, x[:, 1], color=BLUE, label=f"True yaw rate at {f_s} Hz")
        axes.plot(t, x_hat[:, 1], color=RED, label=f"Estimate at {f_s} Hz")
        legend(axes)
    return new.figures


def plotExINSwaveFilter(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Compare the notch filters of ``exINSwaveFilter``, with and without LP."""
    t = data["time"]
    with figures(basename, display) as new:
        figure = new(1, "INS wave filtering", (11, 8))
        for row, (suffix, title) in enumerate(
            (("", "Notch Filters"), ("_LP", "Notch + LP Filters"))
        ):
            axes = panel(
                figure,
                2,
                1,
                row + 1,
                xlabel=_TIME,
                ylabel="Amplitude",
                title=f"Comparison of {title} for INS Wave Filtering",
            )
            axes.plot(t, data["u"], color=GREEN, label="LF+WF test signal")
            axes.plot(t, data["u_LF"], color=BLACK, label="Sawtooth LF signal")
            axes.plot(t, data["y_RK4" + suffix], color=BLUE, label="RK4 filter")
            axes.plot(t, data["y_IIR" + suffix], color=RED, label="IIR filter")
            legend(axes)
    return new.figures


def plotExWaveFreqObserver(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Plot the estimated wave encounter frequency of ``exWaveFreqObserver``."""
    t = data["time"]
    with figures(basename, display) as new:
        figure = new(1, "Wave frequency observer", (10, 7))
        axes = panel(
            figure,
            2,
            1,
            1,
            xlabel=_TIME,
            ylabel="rad/s",
            title="Wave Frequency Estimation using Nonlinear Observer",
        )
        axes.axhline(data["omega_0"], color=BLACK, linewidth=2, label="True frequency")
        axes.plot(t, data["omega_e"], color=BLUE, label="Estimated frequency")
        legend(axes)
        axes = panel(figure, 2, 1, 2, xlabel=_TIME, title="Position measurement")
        axes.plot(t, data["u"], color=GREEN, label="LF+WF test signal")
        axes.plot(t, data["u_LF"], color=BLACK, label="Sawtooth LF signal")
        legend(axes)
    return new.figures


def _heading_filter(new: Figures, data: Mapping, title: str, bias_label: str) -> dict:
    """Figures 1 and 2 of the two autopilots with wave filtering."""
    t = data["time"]
    names = ("psi", "r", "delta", "delta_c", "psi_w", "y")
    names = (*names, "psi_w_hat", "psi_hat", "r_hat", "b_hat")
    deg = {name: np.rad2deg(data[name]) for name in names}
    figure = new(1, "Heading and wave filtering", (10, 9))
    axes = panel(figure, 3, 1, 1, ylabel="Heading (deg)", title=title)
    axes.plot(t, deg["y"], color=_SILVER, label="Compass (LF + WF)")
    axes.plot(t, deg["psi"], color=BLUE, label="True LF heading")
    axes.plot(t, deg["psi_hat"], color=RED, label="Estimated LF heading")
    setpoint = np.full(t.size, np.rad2deg(data["psi_ref"]))
    axes.plot(t, setpoint, "--", color=BLACK, label="Setpoint")
    axes.legend(loc="lower right")
    axes = panel(figure, 3, 1, 2, ylabel="WF heading (deg)")
    axes.plot(t, deg["psi_w"], color=BLUE, label="True")
    axes.plot(t, deg["psi_w_hat"], color=RED, label="Estimated")
    axes.set_xlim(max(0, t[-1] - 100), t[-1])  # the last 100 s of wave motion
    legend(axes)
    axes = panel(figure, 3, 1, 3, xlabel=_TIME, ylabel="Yaw rate (deg/s)")
    axes.plot(t, deg["r"], color=BLUE, label="True LF rate")
    axes.plot(t, deg["r_hat"], color=RED, label="Estimated LF rate")
    legend(axes)

    figure = new(2, "Rudder and bias", (10, 7))
    axes = panel(
        figure,
        2,
        1,
        1,
        ylabel="Rudder (deg)",
        title="Rudder response and estimated bias",
    )
    axes.plot(t, deg["delta_c"], "--", color=RED, label="Command")
    axes.plot(t, deg["delta"], color=BLUE, label="Actual")
    legend(axes)
    axes = panel(figure, 2, 1, 2, xlabel=_TIME, ylabel=bias_label)
    bias = data["bias_true"] if "bias_true" in data else data["b_true"]
    axes.plot(t, np.broadcast_to(np.rad2deg(bias), t.shape), color=BLUE,
              label="True bias")  # fmt: skip
    axes.plot(t, deg["b_hat"], color=RED, label="Estimated bias")
    legend(axes)
    return deg


def plotExKalmanWavefilterAutopilot(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Plot the autopilot with Kalman wave filtering."""
    with figures(basename, display) as new:
        title = "Discrete-time Kalman wave filtering and PID control"
        _heading_filter(new, data, title, "Rudder bias (deg)")
    return new.figures


def plotExPassiveWavefilterAutopilot(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Plot the autopilot with passive wave filtering.

    Figure 3 shows the yaw rate if it is measured (``sensor_option`` 2).
    """
    gyro = data["sensor_option"] == 2
    sensors = "Yaw angle and yaw rate" if gyro else "Yaw angle only"
    bias_label = "Rate-gyro bias (deg/s)" if gyro else "Rudder bias (deg)"
    t = data["time"]
    with figures(basename, display) as new:
        title = f"Passive wave filtering: {sensors}"
        deg = _heading_filter(new, data, title, bias_label)
        if gyro:
            figure = new(3, "Yaw-rate measurement", (10, 7))
            axes = panel(
                figure,
                2,
                1,
                1,
                ylabel="Yaw rate (deg/s)",
                title="Raw gyro measurement includes wave-frequency motion and bias",
            )
            axes.plot(t, np.rad2deg(data["y_r"]), color="#999999")
            axes = panel(
                figure,
                2,
                1,
                2,
                xlabel=_TIME,
                ylabel="Yaw rate (deg/s)",
                title="Notch and low-pass filtering reveal the LF yaw rate",
            )
            axes.plot(t, deg["r"], color=BLUE, label="True LF yaw rate")
            axes.plot(t, deg["r_hat"], color=RED, label="Filtered gyro rate")
            legend(axes)
    return new.figures


def _scaled(values: Array, scale: float) -> Array:
    """Degrees for the third column (heading), and ``scale`` for the others."""
    values = np.array(values, dtype=float)
    values[:, :2] *= scale
    values[:, 2] = np.rad2deg(values[:, 2]) * scale
    return values


def plotExPassiveWavefilterDP(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Plot the dynamic positioning of ``exPassiveWavefilterDP``.

    Positions, wave-frequency motion, velocities, loads and estimated
    environmental loads are in figures 1 to 5, and the North-East track in
    figure 6.
    """
    t = data["time"]
    full = f"L = {data['L_full']:.2f} m"
    deg = {
        name: _scaled(data[name], 1)
        for name in ("eta", "nu", "eta_w", "y", "eta_hat", "nu_hat", "eta_w_hat")
    }
    deg["eta_command"] = _scaled(data["eta_command"], 1)
    loads = {name: data[name] / 1000 for name in ("b_hat", "tau", "tau_command")}
    b_true = np.broadcast_to(data["b_true"] / 1000, (t.size, 3))
    positions = ("North (m)", "East (m)", "Heading (deg)")
    specs = (
        (
            "Positions and Heading",
            f"Full-scale DP wave filtering: {full}",
            positions,
            (
                (deg["y"], "-", _SILVER, "Measured (LF + WF)"),
                (deg["eta"], "-", BLUE, "True LF"),
                (deg["eta_hat"], "-", RED, "Estimated LF"),
                (deg["eta_command"], "--", BLACK, "Setpoint"),
            ),
        ),
        (
            "Wave-Frequency Motion",
            "Wave-frequency position and heading",
            positions,
            (
                (deg["eta_w"], "-", BLUE, "True WF"),
                (deg["eta_w_hat"], "-", RED, "Estimated WF"),
            ),
        ),
        (
            "Velocities",
            "Body-fixed velocities estimated from position and heading",
            ("Surge u (m/s)", "Sway v (m/s)", "Yaw rate (deg/s)"),
            (
                (deg["nu"], "-", BLUE, "True LF"),
                (deg["nu_hat"], "-", RED, "Estimated LF"),
            ),
        ),
        (
            "Control Loads",
            "DP control forces and moment",
            ("Surge force (kN)", "Sway force (kN)", "Yaw moment (kNm)"),
            (
                (loads["tau_command"], "--", RED, "Command"),
                (loads["tau"], "-", BLUE, "Applied"),
            ),
        ),
        (
            "Environmental Loads",
            "Environmental loads estimated in NED",
            ("North load (kN)", "East load (kN)", "Yaw moment (kNm)"),
            (
                (b_true, "-", BLUE, "True bias"),
                (loads["b_hat"], "-", RED, "Estimated bias"),
            ),
        ),
    )
    with figures(basename, display) as new:
        for number, (name, title, labels, lines) in enumerate(specs, 1):
            figure = new(number, name, (10, 8))
            for dof in range(3):
                axes = panel(figure, 3, 1, dof + 1, ylabel=labels[dof])
                for values, style, color, label in lines:
                    axes.plot(t, values[:, dof], style, color=color, label=label)
                if number == 2:
                    axes.set_xlim(max(0, t[-1] - 100), t[-1])
                if dof == 0:
                    axes.set_title(title)
                    legend(axes)
            axes.set_xlabel("Full-scale time (s)")

        figure = new(6, "North-East track", (8, 8))
        title = f"Full-scale dynamic positioning: {full}"
        axes = panel(
            figure, 1, 1, 1, xlabel="East (m)", ylabel="North (m)", title=title
        )
        for name, color, label in (
            ("y", _SILVER, "GNSS (LF + WF)"),
            ("eta", BLUE, "True LF"),
            ("eta_hat", RED, "Estimated LF"),
        ):
            axes.plot(data[name][:, 1], data[name][:, 0], color=color, label=label)
        eta_ref = data["eta_ref"]
        axes.plot(
            eta_ref[1], eta_ref[0], "x", color=BLACK, markersize=10, label="Setpoint"
        )
        axes.set_aspect("equal", adjustable="datalim")
        legend(axes)
    return new.figures


def plotExPassiveObs(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Bode plot of the observer transfer functions and the wave spectrum."""
    w = data["w"]
    with figures(basename, display) as new:
        figure = new(1, "Passive observer", (9, 7))
        gain = panel(figure, 2, 1, 1, ylabel="Magnitude (dB)", title="Bode diagram")
        phase = panel(figure, 2, 1, 2, xlabel="Frequency (rad/s)", ylabel="Phase (deg)")
        names = ("Surge", "Sway", "Yaw", "Wave spectrum")
        for H, name in zip((*data["H"], data["wave"]), names, strict=True):
            gain.semilogx(w, 20 * np.log10(np.abs(H)), label=name, linewidth=2)
            phase.semilogx(w, np.rad2deg(np.unwrap(np.angle(H))), linewidth=2)
        gain.legend(loc="lower left")
    return new.figures


def plotExOtterEKF(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Plot the Otter propellers, states and estimates of ``exOtterEKF``.

    Figure 1 has the propeller speeds, figure 2 the velocities, positions and
    attitude, and figure 3 the path, speed and course.
    """
    t, x, x_prd, n = data["time"], data["x"], data["x_prd"], data["n"]
    nu, eta = x[:, :6], x[:, 6:12]
    x_hat, y_hat, U_g_hat, chi_hat, omega_hat = x_prd.T
    with figures(basename, display) as new:
        figure = new(1, "Propeller revolutions", (9, 5))
        axes = panel(
            figure, 1, 1, 1, xlabel=_TIME, title="Propeller revolutions (rad/s)"
        )
        axes.plot(t, n[:, 0], color=GREEN, label="$n_1$ left propeller")
        axes.plot(t, n[:, 1], color=BLACK, label="$n_2$ right propeller")
        legend(axes)

        figure = new(2, "Velocities, positions and attitude", (11, 14))
        velocities = ("Surge velocity (m/s)", "Sway velocity (m/s)")
        velocities += ("Heave velocity (m/s)", "Roll rate (deg/s)")
        velocities += ("Pitch rate (deg/s)", "Yaw rate (deg/s)")
        angles = ("Roll angle (deg)", "Pitch angle (deg)", "Yaw angle (deg)")
        for dof, title in enumerate(velocities):
            axes = panel(figure, 6, 2, 2 * dof + 1, title=title)
            axes.plot(t, nu[:, dof] if dof < 3 else np.rad2deg(nu[:, dof]))
            if dof == 2:
                axes.invert_yaxis()  # w is positive downwards
        axes.set_xlabel(_TIME)
        for dof, (title, estimate) in enumerate(
            (("North position (m)", x_hat), ("East position (m)", y_hat))
        ):
            axes = panel(figure, 6, 2, 2 * dof + 2, title=title)
            axes.plot(t, eta[:, dof], label="True")
            axes.plot(t, estimate, label="Estimate")
            legend(axes)
        axes = panel(figure, 6, 2, 6, title="Down position (m)")
        axes.plot(t, eta[:, 2])
        axes.invert_yaxis()
        for dof, title in enumerate(angles):
            axes = panel(figure, 6, 2, 2 * dof + 8, title=title)
            axes.plot(t, np.rad2deg(eta[:, 3 + dof]))
        axes.set_xlabel(_TIME)

        figure = new(3, "Path, speed and course", (10, 8))
        axes = panel(
            figure,
            2,
            2,
            1,
            xlabel="East position (m)",
            ylabel="North position (m)",
            title="North-East positions (m)",
        )
        axes.plot(eta[:, 1], eta[:, 0], "-.", label="True")
        axes.plot(y_hat, x_hat, label="Estimate")
        axes.set_aspect("equal", adjustable="datalim")
        axes.legend(loc="upper left")
        axes = panel(figure, 2, 2, 2, xlabel=_TIME, title="SOG (m/s)")
        axes.plot(t, data["U_g"], "-.", label="True")
        axes.plot(t, U_g_hat, label="Estimate")
        legend(axes)
        axes = panel(figure, 2, 2, 3, xlabel=_TIME, title="Course rate (deg/s)")
        axes.plot(t, np.rad2deg(omega_hat), color=RED, label="Estimate")
        axes.legend(loc="upper left")
        axes = panel(figure, 2, 2, 4, xlabel=_TIME, title="COG (deg)")
        axes.plot(t, np.rad2deg(data["chi"]), "-.", label="True")
        axes.plot(t, np.rad2deg(chi_hat), label="Estimate")
        axes.set_ylim(-20, 25)
        axes.legend(loc="lower left")
    return new.figures
