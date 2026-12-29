"""Attitude estimation ported from MSS ``INS/functions``.

``imu_meas`` is [f_imu, w_imu] followed by the magnetometer (9 elements), a
compass heading (7 elements) or nothing (6 elements).
"""

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.linalg import expm

from ..library.kinematics import Rquat, Smtrx, Tquat, quatprod, ssa
from ..library.numerical_methods import invQR

Array = NDArray[np.float64]


def _down(R: Array) -> Array:
    """Direction of the specific force at rest, in BODY."""
    return R.T @ np.array([0.0, 0, -1])


def _unit(v: Array) -> Array:
    return v / np.linalg.norm(v)


def quatObserver(
    quat: ArrayLike,
    b_ars: ArrayLike,
    h: float,
    Ki: ArrayLike,
    k1: float,
    k2: float,
    m_ref: ArrayLike,
    imu_meas: ArrayLike,
) -> tuple[Array, Array]:
    """Nonlinear attitude observer. Return ``(quat, b_ars)`` at the next step.

    The integral gain ``Ki`` of the bias estimate is a scalar or a 3x3 matrix.

    MATLAB documentation
    --------------------
    From ``INS/functions/quatObserver.m``:

    This function computes the updated unit quaternion q[k+1], representing
    the orientation between the BODY and NED frames, as well as the bias
    b_ars[k+1] of the attitude rate sensor (ARS) in a high-performance
    nonlinear observer (Mahony, Hamel and Pflimlin, 2008) (Grip et al 2013).
    The function  supports both predictor mode (IMU only) and corrector mode
    (IMU with aiding measurements).

      % Predictor (6-DOF IMU only)
         [quat, b_ars] = quatObserver(quat, b_ars, h, Ki, k1, k2, m_ref, ...
             [f_imu', w_imu'])
      % Corrector (6-DOF IMU + compass aiding)
         [quat, b_ars] = quatObserver(quat, b_ars, h, Ki, k1, k2, m_ref, ...
             [f_imu', w_imu', psi])
      % Corrector (9-DOF IMU with magnetometer aiding)
         [quat, b_ars] = quatObserver(quat, b_ars, h, Ki, k1, k2, m_ref, ...
             [f_imu', w_imu', m_imu'])

    With magnetometer aiding, the injection uses two reference vectors:
      sigma = k1 * cross(v1, R' * v01) + k2 * cross(v2, R' * v02)
    With scalar compass aiding, the second term is the wrapped yaw error
    about the NED down axis, expressed in BODY.

    Continuous-time observer
      quat_dot = Tquat(w_imu - b_ars + sigma) * quat
      b_ars_dot = -Ki * sigma

    Discrete-time observer with the corrected angular rate held constant
    over each sample interval:
      quat = expm( Tquat(w_imu - b_ars + sigma) * h ) * quat
      quat = quat / sqrt(quat' * quat)
      b_ars = b_ars - h * Ki * sigma

    Inputs:
      quat[k]   - 4x1 vector representing the current quaternion quat[k]
                  estimate
      b_ars[k]  - 3x1 vector representing the current bias of the attitude
                  rate sensor (ARS)
      h         - Sampling time for the observer update
      Ki        - 3x3 diagonal integral gain matrix for bias estimation
      k1        - Gain for the injections term associated with the specific
                  force measurement vector
      k2        - Gain for the magnetic field vector or scalar compass heading
      m_ref     - 3x1 vector representing the reference magnetic field vector
                  expressed in NED. The reference signal m_ref = R^n_b * m_imu
                  can be computed during initial calibration, see
                  staticRollPitchYaw.m
     imu_meas[k] - Measurement vector:
                     [f_imu', w_imu', m_imu'] (9x1) accel, gyro, mag
                     [f_imu', w_imu', psi]    (7x1) accel, gyro, compass yaw
                     [f_imu', w_imu']         (6x1) accel, gyro only
                  f_imu[k] : 3x1 High-rate IMU specific force measurements.
                  w_imu[k] : 3x1 High-rate IMU angular velocity measurements.
                  m_imu[k] : 3x1 Low-rate IMU magnetic field measurements.
                  psi[k]   : 1x1 Low-rate compass measurement.

                  The IMU axes are assumed to be oriented forward-starboard-down.

    Outputs:
      quat[k+1]  - 4x1 vector representing the updated unit quaternion estimate
      b_ars[k+1] - 3x1 vector representing the updated ARS bias estimate

    References:
      H. F. Grip, T. I. Fossen, T. A. Johansen, and A. Saberi (2013).
          Nonlinear Observer for GNSS-Aided Inertial Navigation with
          Quaternion-Based Attitude Estimation. American Control Conference,
          Washington DC, USA, IEEE Xplore, pp. 272-279.
          doi.org/10.1109/ACC.2013.6579849
      T. I. Fossen (2027). Handbook of Marine Craft Hydrodynamics and
          Motion Control. 3rd Edition, Wiley.

    Original author: Thor I. Fossen
    Date:      2024-08-20
    Revisions:
      2025-06-17 Modified to accept compass measurements.
      2026-11-06 Inject the compass heading error about the NED down axis.
    """
    quat = np.asarray(quat, dtype=float).ravel()
    b_ars = np.asarray(b_ars, dtype=float).ravel()
    imu = np.asarray(imu_meas, dtype=float).ravel()
    R = Rquat(quat)
    f_imu, w_imu = imu[:3], imu[3:6]

    sigma = np.zeros(3)
    if imu.size == 9:
        v01 = _down(R)
        v02 = R.T @ _unit(np.asarray(m_ref, dtype=float).ravel())
        sigma = k1 * np.cross(_unit(f_imu), v01) + k2 * np.cross(_unit(imu[6:]), v02)
    elif imu.size == 7:
        psi_hat = np.arctan2(R[1, 0], R[0, 0])
        sigma = k1 * np.cross(_unit(f_imu), _down(R)) + k2 * ssa(imu[6] - psi_hat) * (
            R.T @ np.array([0.0, 0, 1])
        )

    quat = expm(Tquat(w_imu - b_ars + sigma) * h) @ quat
    Ki = np.asarray(Ki, dtype=float)
    correction = Ki @ sigma if Ki.ndim == 2 else Ki * sigma
    return _unit(quat), b_ars - h * correction


def quatMEKF(
    quat: ArrayLike,
    b_ars: ArrayLike,
    P_prd: ArrayLike,
    h: float,
    Qd: ArrayLike,
    Rd: ArrayLike,
    T_ars: float,
    m_ref: ArrayLike,
    imu_meas: ArrayLike,
) -> tuple[Array, Array, Array]:
    """Multiplicative extended Kalman filter for attitude and gyro bias.

    Return ``(quat, b_ars, P_prd)``. With 6 measurements there is no aiding.

    MATLAB documentation
    --------------------
    From ``INS/functions/quatMEKF.m``:

    This function computes the updated unit quaternion q[k+1], representing
    the orientation between the BODY and NED frames, as well as the bias
    b_ars[k+1] of the attitude rate sensor (ARS) in a high-performance
    Multiplicative Extended Kalman Filter (MEKF) for quaternion attitude
    estimation (Markley and Crassidis, 2014). The MEKF uses high-rate inertial
    measurements from a 9-DOF inertial measurement unit (IMU). The function
    supports both predictor mode (IMU only) and corrector mode (IMU with
    aiding measurements).

      % Predictor (6-DOF IMU only)
         [quat, b_ars, P_prd] = quatMEKF(quat, b_ars, P_prd, h, Qd, Rd, m_ref, ...
             [f_imu', w_imu'])
      % Corrector (6-DOF IMU + compass aiding)
         [quat, b_ars, P_prd] = quatMEKF(quat, b_ars, P_prd, h, Qd, Rd, m_ref, ...
             [f_imu', w_imu', psi])
      % Corrector (9-DOF IMU + magnetometer aiding)
         [quat, b_ars, P_prd] = quatMEKF(quat, b_ars, P_prd, h, Qd, Rd, m_ref, ...
             [f_imu', w_imu', m_imu'])

    The quaternion product injection term is implemented using two reference
    vectors v01 (gravity) and v02 (magnetic field or compass).

    Inputs:
      quat[k]   - 4x1 vector representing the current quaternion quat[k]
                  estimate
      b_ars[k]  - 3x1 vector representing the current bias of the attitude
                  rate sensor (ARS)
      P_prd[k]  - 6x6 error-state covariance matrix
      h         - Sampling time for the observer update
      Qd        - 6x6 process covariance matrix
      Rd        - Measurement covariance matrix:
                      6x6 for gravity and magnetometer aiding,
                      4x4 for gravity and compass aiding.
      T_ars     - Angular rate bias time constant in seconds.
      m_ref     - 3x1 vector representing the reference magnetic field vector
                  expressed in NED. The reference signal m_ref = R^n_b * m_imu
                  can be computed during initial calibration, see
                  staticRollPitchYaw.m
     imu_meas[k] - Measurement vector:
                     [f_imu', w_imu', m_imu'] (9x1) accel, gyro, mag
                     [f_imu', w_imu', psi]    (7x1) accel, gyro, compass yaw
                     [f_imu', w_imu']         (6x1) accel, gyro only
                  f_imu[k] : 3x1 High-rate IMU specific force measurements.
                  w_imu[k] : 3x1 High-rate IMU angular velocity measurements.
                  m_imu[k] : 3x1 Low-rate IMU magnetic field measurements.
                  psi[k]   : 1x1 Low-rate compass measurement.

                  The IMU axes are assumed to be oriented forward-starboard-down.

    Outputs:
      quat[k+1]  - 4x1 vector representing the updated unit quaternion estimate
      b_ars[k+1] - 3x1 vector representing the updated ARS bias estimate

    References:
      Crassidis, J. L., F. L. Markley and Y. Cheng (2007). Survey of Nonlinear
          Attitude Estimation Methods. Journal of Guidance, Control and Dynamics
          30(1), 12-28.

      Markley, F. L. and J. L. Crassidis (2014). Fundamentals of Spacecraft
          Attitude Determination and Control, Volume 33 of Space Technology
          Library. Springer-Verlag, New York.

      Fossen, T. I. (2027). Handbook of Marine Craft Hydrodynamics and
          Motion Control. 3rd Edition, Wiley.

    Original author: Thor I. Fossen
    Date:      2025-11-05
    Revisions:
      2026-11-06: The nominal bias decays with the time constant of the error
                  model, b[k+1] = exp(-h/T) * b[k]; it was held between
                  corrections.
    """
    quat = np.asarray(quat, dtype=float).ravel()
    b_ars = np.asarray(b_ars, dtype=float).ravel()
    P_prd = np.asarray(P_prd, dtype=float)
    imu = np.asarray(imu_meas, dtype=float).ravel()
    if imu.size not in (6, 7, 9):
        raise ValueError("imu_meas must have 6, 7 or 9 elements")
    R = Rquat(quat)
    w_imu = imu[3:6]
    zero, eye = np.zeros((3, 3)), np.eye(3)

    P_hat = P_prd
    if imu.size != 6:
        v01 = _down(R)
        v1 = _unit(imu[:3])
        if imu.size == 9:
            v02 = R.T @ _unit(np.asarray(m_ref, dtype=float).ravel())
            Cd = np.block([[Smtrx(v01), zero], [Smtrx(v02), zero]])
            delta_y = np.concatenate((v1 - v01, _unit(imu[6:]) - v02))
        else:
            c_psi = np.array([0, R[2, 1], R[2, 2]]) / (R[2, 1] ** 2 + R[2, 2] ** 2)
            Cd = np.vstack(
                (np.hstack((Smtrx(v01), zero)), np.concatenate((c_psi, np.zeros(3))))
            )
            psi_error = ssa(imu[6] - np.arctan2(R[1, 0], R[0, 0]))
            delta_y = np.append(v1 - v01, psi_error)
        Rd = np.asarray(Rd, dtype=float)
        K = P_prd @ Cd.T @ invQR(Cd @ P_prd @ Cd.T + Rd)
        IKC = np.eye(P_prd.shape[0]) - K @ Cd
        delta_x = K @ delta_y
        P_hat = IKC @ P_prd @ IKC.T + K @ Rd @ K.T
        delta_a = delta_x[:3]
        delta_q = np.append(2, delta_a) / np.sqrt(4 + delta_a @ delta_a)
        b_ars = b_ars + delta_x[3:]
        quat = _unit(quatprod(quat, delta_q))

    A = np.block([[-Smtrx(w_imu - b_ars), -eye], [zero, -1 / T_ars * eye]])
    Ad = expm(A * h)
    Ed = h * np.block([[-eye, zero], [zero, eye]])
    P_prd = Ad @ P_hat @ Ad.T + Ed @ np.asarray(Qd, dtype=float) @ Ed.T
    quat = _unit(expm(Tquat(w_imu - b_ars) * h) @ quat)
    return quat, np.exp(-h / T_ars) * b_ars, P_prd


def acc2rollpitch(
    f_imu: ArrayLike, b_acc: ArrayLike | None = None
) -> tuple[Array, Array]:
    """Roll and pitch angles from accelerometer data.

    ``f_imu`` is one measurement or an (n, 3) array; the angles have the same
    number of rows.

    MATLAB documentation
    --------------------
    From ``INS/functions/acc2rollpitch.m``:

    The function [phi, theta] = acc2rollpitch(f_imu, b_acc) computes the static
    roll-pitch angles phi and theta from 3-axis specific force measurements
    f_imu = [fx, fy, fz] for multiple sets of measurements (n x 3) or one
    measurement (1 x 3) or (3 x 1). The 3x1 vector b_acc is an optional
    acceleration bias compensation term satisfying f = f_imu - b_acc. For the NED
    reference frame, the IMU should measure f = [0 0 -g]' at rest when leveled.

    Original author: Thor I. Fossen
    Date:      2020-03-20
    Revisions:
      2026-08-25 : Replaced atan with atan2 for correct 4-quadrant handling.
      2026-10-07 : Moved from GNC to INS/functions.
    """
    f = np.asarray(f_imu, dtype=float)
    if f.ndim == 2 and f.shape == (3, 1):
        f = f.ravel()
    if f.shape[-1] != 3 or f.ndim > 2:
        raise ValueError("f_imu must have 3 columns [fx, fy, fz]")
    if b_acc is not None:
        f = f - np.asarray(b_acc, dtype=float).ravel()
    fx, fy, fz = np.moveaxis(f, -1, 0)
    return np.arctan2(-fy, -fz), np.arctan2(fx, np.sqrt(fy**2 + fz**2))


def staticRollPitchYaw(
    f_imu: ArrayLike, m_imu: ArrayLike | None = None
) -> tuple[Array, Array, Array]:
    """Return ``(phi, theta, psi)`` from accelerometer and magnetometer data.

    Without ``m_imu``, ``psi`` is zero.

    MATLAB documentation
    --------------------
    From ``INS/functions/staticRollPitchYaw.m``:

    This function computes static roll, pitch, and magnetic heading
    (phi, theta, psi) from 3-axis specific force and magnetometer measurements
    expressed in the BODY frame. If only specific force is used as input, the
    function returns the static roll and pitch angles.
    The BODY axes are forward-starboard-down, and the navigation axes are NED.

    For positive-east magnetic declination delta, the true NED yaw angle and
    magnetic field reference vector are

       psi_true = ssa(psi + delta)
       m_ref = Rzyx(phi,theta,psi_true) * m_imu

    The NED reference vector can be used by quatObserver.m to compute the
    attitude of a moving rigid body. This assumes that the IMU is initially
    at rest when phi, theta, and psi are computed.

    Syntax:
      [phi, theta, psi] = staticRollPitchYaw(f_imu, m_imu)
      [phi, theta] = staticRollPitchYaw(f_imu)

    Inputs:
      f_imu : A matrix of size Nx3, where each row contains the specific force
              measurements [fx, fy, fz] expressed in BODY.
      m_imu : (Optional) A matrix of size Nx3, where each row contains the
              magnetometer measurements [mx, my, mz] expressed in BODY.

    Outputs:
      phi   : NX1 vector of roll angles in radians.
      theta : Nx1 vector of pitch angles in radians.
      psi   : Nx1 vector of magnetic yaw angles in radians.

    Original author: Thor I. Fossen
    Date:      2024-08-17
    Revisions:
      2026-10-07 : Corrected IMU references and FSD/NED heading sign (E. Krizman)
    """
    f = np.asarray(f_imu, dtype=float)
    if f.ndim == 0 or f.shape[-1] != 3:
        raise ValueError("f_imu should have 3 columns")
    phi, theta = acc2rollpitch(f)
    if m_imu is None:
        return phi, theta, np.zeros_like(phi)
    m = np.asarray(m_imu, dtype=float)
    if m.shape != f.shape:
        raise ValueError("m_imu must have the same shape as f_imu")
    mx, my, mz = np.moveaxis(m, -1, 0)
    hx = (
        mx * np.cos(theta)
        + my * np.sin(phi) * np.sin(theta)
        + mz * np.cos(phi) * np.sin(theta)
    )
    hy = my * np.cos(phi) - mz * np.sin(phi)
    return phi, theta, np.arctan2(-hy, hx)


# City, NED magnetic field (nT), longitude and latitude (deg)
_CITIES = (
    ("Trondheim", 13559, 921, 50209, 10.3951, 63.4305),
    ("Oslo", 13500, 900, 50000, 10.7522, 59.9139),
    ("New York", 22000, -5000, 45000, -74.0060, 40.7128),
    ("Tokyo", 30000, 2000, 35000, 139.6917, 35.6895),
    ("Sydney", 25000, 12000, -60000, 151.2093, -33.8688),
    ("Cape Town", 15000, 6000, -40000, 18.4241, -33.9249),
    ("Moscow", 12000, 500, 55000, 37.6173, 55.7558),
    ("São Paulo", 25000, -10000, -20000, -46.6333, -23.5505),
    ("Cairo", 35000, 1000, 30000, 31.2357, 30.0444),
    ("Beijing", 40000, 7000, 50000, 116.4074, 39.9042),
    ("London", 20000, -500, 48000, -0.1278, 51.5074),
    ("Paris", 21000, 600, 47000, 2.3522, 48.8566),
    ("Berlin", 19000, 400, 49000, 13.4050, 52.5200),
    ("Rome", 24000, 800, 46000, 12.4964, 41.9028),
    ("Madrid", 26000, -1000, 44000, -3.7038, 40.4168),
    ("Toronto", 20000, -4000, 43000, -79.3832, 43.6532),
    ("Los Angeles", 22000, 2000, 42000, -118.2437, 34.0522),
    ("Mexico City", 28000, 3000, 41000, -99.1332, 19.4326),
    ("Buenos Aires", 24000, -2000, -25000, -58.3816, -34.6037),
    ("Rio de Janeiro", 26000, -3000, -23000, -43.1729, -22.9068),
    ("Mumbai", 34000, 4000, 25000, 72.8777, 19.0760),
    ("Delhi", 33000, 3500, 26000, 77.1025, 28.7041),
    ("Shanghai", 38000, 5000, 30000, 121.4737, 31.2304),
    ("Hong Kong", 36000, 5500, 28000, 114.1694, 22.3193),
    ("Singapore", 32000, 4000, 10000, 103.8198, 1.3521),
    ("Bangkok", 31000, 3000, 29000, 100.5018, 13.7563),
    ("Istanbul", 23000, 700, 46000, 28.9784, 41.0082),
    ("Johannesburg", 16000, 6500, -42000, 28.0473, -26.2041),
    ("Nairobi", 18000, 5000, -30000, 36.8219, -1.2921),
    ("Moscow", 12000, 500, 55000, 37.6173, 55.7558),
)


def magneticField(index: int) -> tuple[Array, float, float, str]:
    """Return ``(m_ref, l, mu, cityName)`` for one of the 30 upstream cities.

    ``index`` is the upstream number, 1 to 30. ``l`` and ``mu`` are longitude
    and latitude in radians.

    MATLAB documentation
    --------------------
    From ``INS/functions/magneticField.m``:

    This function returns the magnetic field vector, longitude, latitude,
    and city name based on the input index (1 to 30).

     [m_ref, l, mu, cityName] = magneticField(index)

    Inputs:
      index - An integer between 1 and 30 corresponding to a specific city

    Outputs:
      m_ref - 3x1 column vector of magnetic field components [North; East; Down] in nT
      l     - Longitude of the city in radians
      mu    - Latitude of the city in radians
      cityName - Name of the city corresponding to the index

    The magnetic field components are hypothetical values in nanotesla (nT)
    for demonstration purposes. For actual values, use NOAA's online tools.

    To get actual magnetic field data for a specific location:
      1. Visit the NOAA Geomagnetic Calculator:
         https://www.ngdc.noaa.gov/geomag/calculators/magcalc.shtml
      2. Enter the latitude, longitude, altitude, and date.
      3. Retrieve the magnetic field components (North, East, Down) in nT.

    Original author:
      Thor I. Fossen
    Date:
      2024-08-20
    Revisions:
    """
    if index not in range(1, len(_CITIES) + 1):
        raise ValueError("index must be between 1 and 30")
    name, north, east, down, lon, lat = _CITIES[index - 1]
    m_ref = np.array([north, east, down], dtype=float)
    return m_ref, float(np.deg2rad(lon)), float(np.deg2rad(lat)), name
