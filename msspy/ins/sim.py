"""Strapdown INS and attitude estimation simulations, from the MSS ``INS/SIM*.m``.

Each function runs the loop of the script with the same name and returns a
dictionary of time histories, with angles in radians. The menus of MATLAB become
arguments. The figures of ``SIMname`` are drawn by ``plotSIMname``, in this
module.

The sensor noise is drawn from ``rng``; pass a generator for repeatable results.
The scripts that call ``rng(1)`` use a generator seeded with 1 by default.
"""

from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import block_diag

from .._simulation import RandomSource, time_vector
from ..craft import run_module
from ..library.constants import mssConstants
from ..library.kinematics import euler2q, q2euler
from ..library.plotting import (
    BLACK,
    BLUE,
    GREEN,
    RED,
    Axes,
    Figure,
    figures,
    legend,
    panel,
)
from .attitude import magneticField, quatMEKF, quatObserver
from .filters import ins_ahrs, ins_euler, ins_heave, ins_mekf, ins_mekf_psi
from .functions import gravity
from .signals import insSignal

Array = NDArray[np.float64]


def _tolerance(T_final: float) -> float:
    """Tolerance used to decide whether a slow measurement is due."""
    return 10 * np.spacing(max(1.0, T_final))


def _attitude_simulation(
    estimator: Callable[..., Any],
    T_final: float,
    headingFlag: int,
    testSignalNo: int,
    rng: RandomSource | None,
) -> dict:
    """Run ``estimator`` at 1000 Hz with heading measurements at 100 Hz.

    ``estimator(quat, b_ars, imu_meas, m_ref)`` returns the next quaternion and
    bias. The samples of the result are the instants of the slow measurements.
    """
    if headingFlag not in (1, 2):
        raise ValueError("headingFlag must be 1 or 2")
    rng = np.random.default_rng(1) if rng is None else rng
    h_fast, h_slow = 1 / 1000, 1 / 100

    quat = np.array([1.0, 0, 0, 0])
    b_ars_prd = np.zeros(3)
    m_ref, _, mu, _ = magneticField(4)
    x = np.concatenate((np.zeros(12), [0.05, 0.05, -0.1]))

    tol = _tolerance(T_final)
    t = time_vector(T_final, h_fast)
    N_slow = time_vector(T_final, h_slow).size
    euler = np.zeros((N_slow, 3))
    euler_est = np.zeros((N_slow, 3))
    b_ars = np.zeros((N_slow, 3))
    quat_est = np.zeros((N_slow, 4))
    b_ars_est = np.zeros((N_slow, 3))
    k = 0
    for t_i in t:
        x, f_imu, w_imu, m_imu = insSignal(
            x, h_fast, t_i, mu, m_ref, testSignalNo, rng=rng
        )
        slow = t_i + tol >= k * h_slow
        imu_meas = np.concatenate((f_imu, w_imu))
        if slow:
            heading = m_imu if headingFlag == 1 else [x[11]]
            imu_meas = np.concatenate((imu_meas, heading))
        quat, b_ars_prd = estimator(quat, b_ars_prd, h_fast, imu_meas, m_ref)
        if slow:
            euler[k] = x[9:12]
            b_ars[k] = x[12:15]
            quat_est[k] = quat
            b_ars_est[k] = b_ars_prd
            euler_est[k] = q2euler(quat)
            k += 1

    return {
        "t": h_slow * np.arange(N_slow),
        "euler": euler,
        "euler_est": euler_est,
        "b_ars": b_ars,
        "quat_est": quat_est,
        "b_ars_est": b_ars_est,
    }


def SIMquatMEKF(
    T_final: float = 60,
    headingFlag: int = 1,
    testSignalNo: int = 2,
    *,
    rng: RandomSource | None = None,
) -> dict:
    """Attitude estimation with the multiplicative extended Kalman filter.

    Fields: ``t``, ``euler``, ``euler_est``, ``b_ars``, ``quat_est``, ``b_ars_est``.

    Parameters
    ----------
    T_final
        Simulated time (s).
    headingFlag
        Heading aid:
        1: 3-axis magnetometer
        2: compass
    testSignalNo
        IMU test signal:
        1: motion with constant biases
        2: another motion, with slowly varying (Gauss-Markov) biases

    MATLAB documentation
    --------------------
    From ``INS/SIMquatMEKF.m``:

    This script simulates the Multiplicative Extended Kalman Filter (MEKF) for
    quaternion attitude estimation (Markley and Crassidis, 2014). The MEKF uses
    high-rate inertial measurements from a 9-DOF inertial measurement unit
    (IMU). The MEKF can be called either as a corrector (with new measurements)
    or as a predictor (without new measurements). The corrector runs at the
    slowest IMU sensor rate (typically, f_slow is 50 to 100 Hz for a commercial IMU
    magnetometer), while the predictor runs at the high-rate IMU measurement
    frequency (typically, f_fast is 500 to 2000 Hz). It is also possible to use a
    scalar compass measurement (magnetic compass, gyrocompass, GNSS compass, etc.)
    instead of the 3-axis magnetometer measurements.

    Dependencies:
      quatMEKF.m  - MEKF using reference vectors
      magneticField.m - Magnetic field vectors for different cities

    See also: SIMquatObserver.m (nonlinear quaternion-based observer)

    References:
      Crassidis, J. L., F. L. Markley and Y. Cheng (2007). Survey of Nonlinear
          Attitude Estimation Methods. Journal of Guidance, Control and Dynamics
          30(1), 12-28.

      Markley, F. L. and J. L. Crassidis (2014). Fundamentals of Spacecraft
          Attitude Determination and Control, Volume 33 of Space Technology
          Library. Springer-Verlag, New York.

      Fossen, T. I. (2027). Handbook of Marine Craft Hydrodynamics and
          Motion Control. 3rd edition, John Wiley & Sons, Ltd., Chichester, UK.

    Original author: Thor I. Fossen
    Date: 2025-11-05
    Revisions:
    """
    Qd = np.diag([1, 1, 1, 0.1, 0.1, 0.1])
    state = {"P": np.diag([np.deg2rad(20) ** 2] * 3 + [0.5**2] * 3)}
    Rd = 0.1 * np.eye(6 if headingFlag == 1 else 4)
    T_ars = 300

    def estimator(
        quat: Array, b_ars: Array, h: float, imu_meas: Array, m_ref: Array
    ) -> tuple[Array, Array]:
        quat, b_ars, state["P"] = quatMEKF(
            quat, b_ars, state["P"], h, Qd, Rd, T_ars, m_ref, imu_meas
        )
        return quat, b_ars

    return _attitude_simulation(estimator, T_final, headingFlag, testSignalNo, rng)


def SIMquatObserver(
    T_final: float = 60,
    headingFlag: int = 1,
    testSignalNo: int = 2,
    *,
    rng: RandomSource | None = None,
) -> dict:
    """Attitude estimation with the nonlinear quaternion observer.

    The fields are those of ``SIMquatMEKF``.

    Parameters
    ----------
    T_final
        Simulated time (s).
    headingFlag
        Heading aid:
        1: 3-axis magnetometer
        2: compass
    testSignalNo
        IMU test signal:
        1: motion with constant biases
        2: another motion, with slowly varying (Gauss-Markov) biases

    MATLAB documentation
    --------------------
    From ``INS/SIMquatObserver.m``:

    This script simulates the nonlinear quaternion-based attitude observer of
    Mahony et al. (2008) using the vector-cross product representation of Grip
    et al. (2013) with attitude-rate sensor (ARS) bias estimation. The observer
    uses high-rate inertial measurements from a 9-DOF inertial measurement unit
    (IMU). The observer can be called either as a corrector (with new measurements)
    or as a predictor (without new measurements). The corrector runs at the
    slowest IMU sensor rate (typically, f_slow is 50 to 100 Hz for a commercial IMU
    magnetometer), while the observer runs at the high-rate IMU measurement
    frequency (typically, f_fast is 500 to 2000 Hz). It is also possible to use a
    scalar compass measurement (magnetic compass, gyrocompass, GNSS compass, etc.)
    instead of the 3-axis magnetometer measurements.

    See also: SIMquatMEKF.m (MEKF for attitude estimation)

    Dependencies:
      quatObserver.m  - Nonlinear attitude observer using reference vectors
      magneticField.m - Magnetic field vectors for different cities

    References:
      H. F. Grip, T. I. Fossen, T. A. Johansen, and A. Saberi (2013).
         Nonlinear Observer for GNSS-Aided Inertial Navigation with
         Quaternion-Based Attitude Estimation. American Control Conference,
         Washington DC, USA, IEEE Xplore, pp. 272-279.
         doi.org/10.1109/ACC.2013.6579849

     R. Mahony, T. Hamel and J.-M. Pflimlin (2008). Nonlinear Complementary
         Filters on the Special Orthogonal Group. IEEE Transactions on Automatic
         Control 53(5).

      T. I. Fossen (2027). Handbook of Marine Craft Hydrodynamics and
         Motion Control. 3rd edition, John Wiley & Sons, Ltd., Chichester, UK.

    Original author: Thor I. Fossen
    Date: 2024-08-20
    Revisions:
      2025-06-17 Modified to accept compass measurements.
    """
    k1, k2 = (1000, 500) if headingFlag == 1 else (1500, 50)
    Ki = 0.3 * np.eye(3)

    def estimator(
        quat: Array, b_ars: Array, h: float, imu_meas: Array, m_ref: Array
    ) -> tuple[Array, Array]:
        return quatObserver(quat, b_ars, h, Ki, k1, k2, m_ref, imu_meas)

    return _attitude_simulation(estimator, T_final, headingFlag, testSignalNo, rng)


def SIMaidedINSheave(T_final: float = 200, *, rng: RandomSource | None = None) -> dict:
    """Heave estimation with an INS aided by pressure measurements at 10 Hz.

    Fields: ``t``, ``x`` (true down position, velocity and accelerometer bias),
    ``x_hat`` (their estimates), ``t_m`` and ``y_m`` (depth measurements), and
    the sampling frequencies ``f_s`` and ``f_pos`` (Hz).

    Parameters
    ----------
    T_final
        Simulated time (s).

    MATLAB documentation
    --------------------
    From ``INS/SIMaidedINSheave.m``:

    This script simulates an Inertial Navigation System (INS) aided by pressure
    measurements:

      p = p_0 + rho * g * z

    using the Error-State Kalman Filter (ESKF). The pressure measurement frequency
    f_pos (typically 10 to 100 Hz) can be chosen smaller or equal to the sampling
    frequency f_s (typically 1000 Hz), which is equal to the Inertial Measurement
    Unit (IMU) measurement frequency.

    Dependencies:
      ins_heave.m     - Feedback ESKF for INS aided by pressure measurements.
      magneticField.m - Magnetic field vectors for different cities.

    References:
      T. I. Fossen (2027). Handbook of Marine Craft Hydrodynamics and Motion
       Control, 3rd edition, John Wiley & Sons. Ltd., Chichester, UK.

    Original author: Thor I. Fossen
    Date: 2024-11-02
    Revisions:
    """
    rng = np.random.default_rng() if rng is None else rng
    h, h_pos = 1 / 1000, 1 / 10
    p_0 = 101325
    rho = mssConstants().rho_water
    m_ref, _, mu, _ = magneticField(1)
    g = gravity(mu)

    T_acc = np.inf
    sigma_z = 0.01
    sigma_p = rho * g * sigma_z
    Rd = sigma_z**2
    P_prd = np.diag([0.5**2, 0.1**2, 0.05**2])
    Qd = np.diag([0.1**2, 1e-4**2])

    x_ins = np.zeros(3)
    x = np.zeros(15)
    x[6:9] = [0.1, 0.3, -0.1]
    x[12:15] = [0.05, 0.1, -0.05]

    tol = _tolerance(T_final)
    t = time_vector(T_final, h)
    estimator = ins_heave()
    truth, estimate = np.zeros((t.size, 3)), np.zeros((t.size, 3))
    t_m, y_m = [], []
    for i, t_i in enumerate(t):
        x, f_imu, _, _ = insSignal(x, h, t_i, mu, m_ref, rng=rng)
        phi, theta = x[9], x[10]
        pressure = ()
        if t_i + tol >= len(t_m) * h_pos:
            p = p_0 + rho * g * x[2] + sigma_p * rng.standard_normal()
            t_m.append(t_i)
            y_m.append((p - p_0) / (rho * g))
            pressure = (p_0, p)
        x_ins, P_prd = estimator(
            x_ins, P_prd, h, Qd, Rd, T_acc, mu, rho, f_imu, phi, theta, *pressure
        )
        truth[i] = x[[2, 5, 8]]
        estimate[i] = x_ins

    return {
        "t": t,
        "x": truth,
        "x_hat": estimate,
        "t_m": np.array(t_m),
        "y_m": np.array(y_m),
        "f_s": 1 / h,
        "f_pos": 1 / h_pos,
    }


def SIMaidedINSeuler(
    T_final: float = 100,
    attitudeMethod: str = "compass",
    aidingMethod: str = "position",
    *,
    rng: RandomSource | None = None,
) -> dict:
    """Aided INS with Euler angles, at 1000 Hz with aiding at 5 Hz.

    Fields: ``t``, ``x`` (true state, see ``insSignal``), ``x_hat = [p, v,
    b_acc]``, ``theta_hat``, ``b_ars_hat`` (NaN with "ahrs") and ``position =
    [t, y_pos]``, and ``attitudeMethod``, ``f_fast`` and ``f_slow`` (Hz).

    Parameters
    ----------
    T_final
        Simulated time (s).
    attitudeMethod
        compass: 15-state filter, with the heading of a compass
        ahrs: 9-state filter, with the attitude of an external AHRS
    aidingMethod
        position: aided by position measurements
        position_velocity: aided by position and velocity measurements

    MATLAB documentation
    --------------------
    From ``INS/SIMaidedINSeuler.m``:

    This function simulates two error-state Kalman filter (ESKF) architectures
    for an inertial navigation system (INS):

      1. A 15-state ESKF in which attitude and ARS bias are estimated using
         IMU, compass, position, and optionally velocity measurements.

      2. A 9-state ESKF in which attitude is supplied by an external
         attitude and heading reference system (AHRS). The ESKF estimates
         position, velocity, and accelerometer bias using position and
         optionally velocity measurements.

    Attitude is parameterized using Euler angles (Fossen, 2027, Chapter 14).

    The aiding frequency f_slow can be selected independently of the high-rate
    IMU frequency f_fast, subject to f_slow <= f_fast.

    Dependencies:
      ins_euler.m
          Feedback ESKF for an INS aided by compass and position  measurements.
          Velocity aiding is optional.

      ins_ahrs.m
          Feedback ESKF for an INS aided by an external AHRS and position
          measurements. Velocity aiding is optional.

      insSignal.m
          INS signal generator.

      magneticField.m
          Magnetic-field reference vectors and latitude for selected cities.

    References:
      T. I. Fossen (2027). Handbook of Marine Craft Hydrodynamics and
      Motion Control, 3rd edition, John Wiley & Sons, Ltd., Chichester, UK.

    Original author: Thor I. Fossen
    Date: 2021-04-26
    Revisions:
      2024-08-20: Using the updated insSignal.m generator.
      2024-11-02: Improved logic for slow position data.
      2026-07-14: Added support for both the 15-state compass-aided ESKF
                  and the 9-state AHRS-assisted ESKF.
    """
    if attitudeMethod not in ("compass", "ahrs"):
        raise ValueError("attitudeMethod must be 'compass' or 'ahrs'")
    if aidingMethod not in ("position", "position_velocity"):
        raise ValueError("aidingMethod must be 'position' or 'position_velocity'")
    rng = np.random.default_rng() if rng is None else rng
    compass = attitudeMethod == "compass"
    useVelocity = aidingMethod == "position_velocity"

    h, h_slow = 1 / 1000, 1 / 5
    sigma_pos, sigma_vel, sigma_psi, sigma_g = 0.05, 0.01, np.deg2rad(1), 0.1
    q_f, q_b_acc, q_w, q_b_ars = 1e-3, 1e-5, 1e-3, 1e-5
    T_acc = T_ars = np.inf

    m_ref, _, mu, _ = magneticField(1)
    x = np.zeros(15)
    x[6:9] = [0.1, 0.3, -0.1]
    x[12:15] = [0.05, 0.1, -0.05]

    R_aiding = [sigma_pos**2] * 3 + ([sigma_vel**2] * 3 if useVelocity else [])
    if compass:
        P_prd = np.eye(15)
        Qd = np.diag(np.repeat([q_f, q_b_acc, q_w, q_b_ars], 3))
        Rd = np.diag(R_aiding + [sigma_g**2] * 3 + [sigma_psi**2])
    else:
        P_prd = np.eye(9)
        Qd = np.diag(np.repeat([q_f, q_b_acc], 3))
        Rd = np.diag(R_aiding)
    x_ins = np.zeros(15 if compass else 9)

    tol = _tolerance(T_final)
    t = time_vector(T_final, h)
    truth = np.zeros((t.size, 15))
    x_hat = np.zeros((t.size, 9))
    theta_hat = np.zeros((t.size, 3))
    b_ars_hat = np.full((t.size, 3), np.nan)
    position = []
    for i, t_i in enumerate(t):
        x, f_imu, w_imu, _ = insSignal(x, h, t_i, mu, m_ref, 1, rng=rng)
        y_psi, y_ahrs = x[11], x[9:12]

        aiding = {}
        if t_i + tol >= len(position) * h_slow:
            y_pos = x[:3] + 0.05 * rng.standard_normal(3)
            y_vel = x[3:6] + 0.01 * rng.standard_normal(3)
            position.append([t_i, *y_pos])
            aiding["y_pos"] = y_pos
            if useVelocity:
                aiding["y_vel"] = y_vel

        if compass:
            imu_meas = np.concatenate((f_imu, w_imu))
            x_ins, P_prd = ins_euler(
                x_ins, P_prd, mu, h, Qd, Rd, T_acc, T_ars, imu_meas, y_psi, **aiding
            )
            theta_hat[i] = x_ins[9:12]
            b_ars_hat[i] = x_ins[12:15]
        else:
            x_ins, P_prd = ins_ahrs(
                x_ins, P_prd, mu, h, Qd, Rd, T_acc, f_imu, y_ahrs, **aiding
            )
            theta_hat[i] = y_ahrs
        truth[i] = x
        x_hat[i] = x_ins[:9]

    return {
        "t": t,
        "x": truth,
        "x_hat": x_hat,
        "theta_hat": theta_hat,
        "b_ars_hat": b_ars_hat,
        "position": np.array(position),
        "attitudeMethod": attitudeMethod,
        "f_fast": 1 / h,
        "f_slow": 1 / h_slow,
    }


def SIMaidedINSquat(
    T_final: float = 60,
    attitudeFlag: int = 2,
    velFlag: bool = False,
    applicationFlag: bool = False,
    pseudoFlag: bool = False,
    *,
    rng: RandomSource | None = None,
) -> dict:
    """Aided INS with a unit quaternion (MEKF), at 1000 Hz with aiding at 5 Hz.

    Fields: ``t``, ``x`` (true state, see ``insSignal``), ``x_ins = [p, v,
    b_acc, q, b_ars]`` (with one more state if ``pseudoFlag``) and ``position =
    [t, y_pos]``, and the sampling frequencies ``f_fast`` and ``f_slow`` (Hz).

    Parameters
    ----------
    T_final
        Simulated time (s).
    attitudeFlag
        Heading aid:
        1: compass
        2: magnetometer
    velFlag
        Aid with velocity measurements, besides position.
    applicationFlag
        Aid with the gravity reference vector, for small roll
        and pitch angles (hovering, station keeping).
    pseudoFlag
        Aid with a pseudo measurement of the mean sea level.

    MATLAB documentation
    --------------------
    From ``INS/SIMaidedINSquat.m``:

    This script simulates an Inertial Navigation System (INS) aided by position
    measurements using the Error-State Kalman Filter (ESKF). The attitude is
    parametrized using unit quaternions and the error states are represented
    by Gibbs vector in a Multiplicative Extended Kalman Filter (MEKF) (Fossen, 2027).

    The ESKF uses high-rate inertial measurements from a 9-DOF inertial measurement
    unit (IMU). The ESKF can be called either as a corrector (with new measurements)
    or as a predictor (without new measurements). The high-rate IMU frequency is
    equal to the sampling frequency f_fast (typically 1000 Hz). Additionally, the
    magnetometer or compass can operate at a slower rate (typically 100 Hz). The
    position measurement frequency f_slow (typically 5 Hz) must be smaller or equal
    to the sampling frequency f_fast.

    Dependencies:
      ins_mekf_psi.m  - Feedback ESKF for INS aided by position measurements
                        y_pos and compass measurements y_psi. The velocity
                        aiding signal y_vel is optionally.
      ins_mekf.m      - Feedback ESKF for INS aided by position measurements
                        y_pos and magnetometer measurements y_mag. The velocity
                        aiding signal y_vel is optionally.
      magneticField.m - Magnetic field vectors for different cities.

    References:
      T. I. Fossen (2027). Handbook of Marine Craft Hydrodynamics and Motion
       Control, 3rd edition, John Wiley & Sons. Ltd., Chichester, UK.

    Original author: Thor I. Fossen
    Date: 2024-04-26
    Revisions:
      2024-08-20 : Using the updated insSignal.m generator
      2024-09-09 : New logic for slow position and magnetometer/compass measurements
      2025-11-11 : Added application modes and pseudo-measurement for average
                   sea level
    """
    if attitudeFlag not in (1, 2):
        raise ValueError("attitudeFlag must be 1 or 2")
    rng = np.random.default_rng() if rng is None else rng
    h, h_slow, h_mag = 1 / 1000, 1 / 5, 1 / 100

    m_ref, _, mu, _ = magneticField(1)
    x = np.zeros(15)
    x[6:9] = [0.1, 0.3, -0.1]
    x[12:15] = [0.05, 0.1, -0.05]

    P_prd = 10 * np.eye(15)
    Qd = np.diag([0.01] * 6 + [0.1] * 3 + [0.001] * 3)
    if pseudoFlag:
        Qd, P_prd = block_diag(Qd, 0.01), block_diag(P_prd, 1)
    Rd = {
        "position": np.eye(3),
        "velocity": 0.1 * np.eye(3),
        "magnetometer": 0.01 * np.eye(3),
        "compass": 0.01,
        "gravityRefVector": 10 * np.eye(3),
        "pseudoMeasSeaLevel": 0.01,
        "applicationFlag": applicationFlag,
        "pseudoFlag": pseudoFlag,
    }
    T_acc = T_ars = np.inf

    x_ins = np.concatenate((np.zeros(9), euler2q(0, 0, 0), np.zeros(3)))
    if pseudoFlag:
        x_ins = np.append(x_ins, 0)

    tol = _tolerance(T_final)
    t = time_vector(T_final, h)
    truth = np.zeros((t.size, 15))
    estimate = np.zeros((t.size, x_ins.size))
    headingIndex = 0
    position = []
    for i, t_i in enumerate(t):
        x, f_imu, w_imu, m_imu = insSignal(x, h, t_i, mu, m_ref, 1, rng=rng)

        imu_meas = np.concatenate((f_imu, w_imu))
        y_psi = None
        if t_i + tol >= headingIndex * h_mag:
            headingIndex += 1
            imu_meas = np.concatenate((imu_meas, m_imu))
            y_psi = x[11]

        aiding = {}
        if t_i + tol >= len(position) * h_slow:
            y_pos = x[:3] + 0.05 * rng.standard_normal(3)
            y_vel = x[3:6] + 0.01 * rng.standard_normal(3)
            position.append([t_i, *y_pos])
            aiding["y_pos"] = y_pos
            if velFlag:
                aiding["y_vel"] = y_vel

        if attitudeFlag == 2:
            x_ins, P_prd = ins_mekf(
                x_ins, P_prd, mu, h, Qd, Rd, T_acc, T_ars, imu_meas, m_ref, **aiding
            )
        else:
            x_ins, P_prd = ins_mekf_psi(
                x_ins,
                P_prd,
                mu,
                h,
                Qd,
                Rd,
                T_acc,
                T_ars,
                f_imu,
                w_imu,
                y_psi,
                **aiding,
            )
        truth[i] = x
        estimate[i] = x_ins

    return {
        "t": t,
        "x": truth,
        "x_ins": estimate,
        "position": np.array(position),
        "f_fast": 1 / h,
        "f_slow": 1 / h_slow,
    }


Array = NDArray[np.float64]

_AXES = (BLUE, GREEN, BLACK)


def _estimates(
    axes: Axes,
    t: Array,
    truth: Array,
    estimate: Array,
    names: Sequence[str],
    truth_name: str,
) -> None:
    """Three true signals in red, three estimates, and their legend."""
    true_lines = axes.plot(t, truth, color=RED, linewidth=1)
    lines = [
        axes.plot(t, estimate[:, i], color=color)[0] for i, color in enumerate(_AXES)
    ]
    legend(axes, [*lines, true_lines[0]], [*names, truth_name])


def _position(
    axes: Axes,
    t: Array,
    t_m: Array,
    y_m: Array,
    estimate: Array,
    f_fast: float,
    f_slow: float,
) -> None:
    """Position measurements as crosses and the three position estimates."""
    measured = axes.plot(t_m, y_m, "x", color=RED)
    lines = [
        axes.plot(t, estimate[:, i], color=color)[0] for i, color in enumerate(_AXES)
    ]
    names = [f"Estimate {n} at {f_fast:g} Hz" for n in ("$x_N$", "$y_E$", "$z_D$")]
    legend(
        axes,
        [*lines, measured[0]],
        [*names, f"Position measurements at {f_slow:g} Hz"],
    )


def _labels(
    symbols: Iterable[str], f_fast: float, prefix: str = "Estimate"
) -> list[str]:
    return [f"{prefix} {symbol} at {f_fast:g} Hz" for symbol in symbols]


_EULER = (r"$\phi$", r"$\theta$", r"$\psi$")


def _attitude_estimation(
    data: Mapping, basename: str | Path | None, display: bool, method: str
) -> dict[int, Figure]:
    t, deg = data["t"], np.rad2deg
    euler = np.array([q2euler(quat) for quat in data["quat_est"]])
    with figures(basename, display) as new:
        figure = new(1, f"{method}: Euler angles", (9, 9))
        for i, (name, symbol) in enumerate(
            zip(("Roll", "Pitch", "Yaw"), _EULER, strict=True)
        ):
            axes = panel(
                figure,
                3,
                1,
                i + 1,
                xlabel="Time (s)",
                title=f"{name} angle [deg]",
            )
            axes.plot(t, deg(data["euler"][:, i]), label=symbol)
            axes.plot(t, deg(euler[:, i]), label=f"{symbol} (estimate)")
            legend(axes)
        figure = new(2, f"{method}: ARS bias", (9, 9))
        for i, (name, axis) in enumerate(
            zip(("roll", "pitch", "yaw"), "xyz", strict=True)
        ):
            symbol = f"$b_{{{axis},ars}}$"
            axes = panel(
                figure, 3, 1, i + 1, xlabel="Time (s)", title=f"ARS {name} bias"
            )
            axes.plot(t, data["b_ars"][:, i], label=symbol)
            axes.plot(t, data["b_ars_est"][:, i], label=f"{symbol} (estimate)")
            legend(axes)
    return new.figures


def plotSIMquatMEKF(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Plot the Euler angles and gyro biases of ``SIMquatMEKF``."""
    return _attitude_estimation(data, basename, display, "MEKF")


def plotSIMquatObserver(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Plot the Euler angles and gyro biases of ``SIMquatObserver``."""
    return _attitude_estimation(data, basename, display, "Nonlinear observer")


def plotSIMaidedINSheave(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Plot the depth, velocity and bias estimates of ``SIMaidedINSheave``."""
    t, x, x_hat = data["t"], data["x"], data["x_hat"]
    f_s, f_pos = data["f_s"], data["f_pos"]
    with figures(basename, display) as new:
        figure = new(1, "Heave estimation", (9, 9))
        axes = panel(figure, 3, 1, 1, xlabel="Time (s)", title="Down position [m]")
        axes.plot(
            data["t_m"],
            data["y_m"],
            "x",
            color=RED,
            label=f"Measurement at {f_pos:g} Hz",
        )
        axes.plot(t, x_hat[:, 0], color=BLUE, label=f"Estimate at {f_s:g} Hz")
        axes.invert_yaxis()  # Down is positive
        legend(axes)
        for i, title, truth in (
            (1, "Down velocity [m/s]", "True down velocity"),
            (2, "Acc bias", "True acc bias"),
        ):
            axes = panel(figure, 3, 1, i + 1, xlabel="Time (s)", title=title)
            axes.plot(t, x[:, i], color=RED, label=f"{truth} at {f_s:g} Hz")
            axes.plot(t, x_hat[:, i], color=BLUE, label=f"Estimate at {f_s:g} Hz")
            if i == 1:  # the Down velocity
                axes.invert_yaxis()
            legend(axes)
    return new.figures


def plotSIMaidedINSeuler(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Plot the navigation states, attitude and gyro bias of the aided INS."""
    t, x, x_hat = data["t"], data["x"], data["x_hat"]
    f_fast, f_slow = data["f_fast"], data["f_slow"]
    position, deg = data["position"], np.rad2deg
    compass = data["attitudeMethod"] == "compass"
    with figures(basename, display) as new:
        figure = new(1, "Translational states", (10, 11))
        axes = panel(figure, 3, 1, 1, xlabel="Time [s]", title="Position [m]")
        _position(axes, t, position[:, 0], position[:, 1:4], x_hat, f_fast, f_slow)
        axes = panel(figure, 3, 1, 2, xlabel="Time [s]", title="Velocity [m/s]")
        _estimates(
            axes,
            t,
            x[:, 3:6],
            x_hat[:, 3:6],
            _labels(("$v_N$", "$v_E$", "$v_D$"), f_fast),
            f"True velocity at {f_fast:g} Hz",
        )
        axes = panel(
            figure,
            3,
            1,
            3,
            xlabel="Time [s]",
            title=r"Accelerometer bias [m/s$^2$]",
        )
        _estimates(
            axes,
            t,
            x[:, 6:9],
            x_hat[:, 6:9],
            _labels((f"$b_{{{a},acc}}$" for a in "xyz"), f_fast),
            f"True accelerometer bias at {f_fast:g} Hz",
        )

        figure = new(2, "Attitude", (10, 8 if compass else 5))
        rows = 2 if compass else 1
        axes = panel(
            figure,
            rows,
            1,
            1,
            xlabel="Time [s]",
            title="Euler angles [deg]" if compass else "AHRS Euler angles [deg]",
        )
        _estimates(
            axes,
            t,
            deg(x[:, 9:12]),
            deg(data["theta_hat"]),
            _labels(_EULER, f_fast, "Estimate" if compass else "AHRS"),
            f"True Euler angles at {f_fast:g} Hz",
        )
        if compass:
            axes = panel(
                figure,
                2,
                1,
                2,
                xlabel="Time [s]",
                title="Angular-rate bias [deg/s]",
            )
            _estimates(
                axes,
                t,
                deg(x[:, 12:15]),
                deg(data["b_ars_hat"]),
                _labels((f"$b_{{{a},ars}}$" for a in "xyz"), f_fast),
                f"True ARS bias at {f_fast:g} Hz",
            )
    return new.figures


def plotSIMaidedINSquat(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Plot the states estimated by the quaternion-based aided INS."""
    t, x, x_ins = data["t"], data["x"], data["x_ins"]
    f_fast, f_slow = data["f_fast"], data["f_slow"]
    position, deg = data["position"], np.rad2deg
    Theta = np.array([q2euler(quat) for quat in x_ins[:, 9:13]])
    with figures(basename, display) as new:
        figure = new(1, "Translational states", (10, 11))
        axes = panel(figure, 3, 1, 1, xlabel="Time [s]", title="Position [m]")
        _position(axes, t, position[:, 0], position[:, 1:4], x_ins, f_fast, f_slow)
        for row, columns, symbols, truth, title in (
            (
                2,
                slice(3, 6),
                ("$v_N$", "$v_E$", "$v_D$"),
                "True velocity",
                "Velocity [m/s]",
            ),
            (
                3,
                slice(6, 9),
                [f"$b_{{{a},acc}}$" for a in "xyz"],
                "True acceleration bias",
                r"Acceleration bias [m/s$^2$]",
            ),
        ):
            axes = panel(figure, 3, 1, row, xlabel="Time [s]", title=title)
            _estimates(
                axes,
                t,
                x[:, columns],
                x_ins[:, columns],
                _labels(symbols, f_fast),
                f"{truth} at {f_fast:g} Hz",
            )

        figure = new(2, "Attitude", (10, 8))
        axes = panel(figure, 2, 1, 1, xlabel="Time [s]", title="Euler angles [deg]")
        _estimates(
            axes,
            t,
            deg(x[:, 9:12]),
            deg(Theta),
            _labels(_EULER, f_fast),
            f"True Euler angles at {f_fast:g} Hz",
        )
        axes = panel(
            figure, 2, 1, 2, xlabel="Time [s]", title="Angular rate bias [deg/s]"
        )
        _estimates(
            axes,
            t,
            deg(x[:, 12:15]),
            deg(x_ins[:, 13:16]),
            _labels((f"$b_{{{a},ars}}$" for a in "xyz"), f_fast),
            f"True ARS bias at {f_fast:g} Hz",
        )
    return new.figures


if __name__ == "__main__":
    raise SystemExit(run_module(__name__))
