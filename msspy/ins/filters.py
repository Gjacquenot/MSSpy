"""Aided inertial navigation filters ported from MSS ``INS/functions``.

Each filter returns ``(x_ins, P_prd)`` for the next time step. A position or
velocity measurement that is not given is not used. As upstream, velocity can
only be given together with position.
"""

from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.linalg import block_diag, expm

from ..library.kinematics import Rquat, Rzyx, Smtrx, Tquat, Tzyx, quatprod, ssa
from ..library.numerical_methods import expm_taylor, rk4
from .functions import gravity

Array = NDArray[np.float64]

_O3 = np.zeros((3, 3))
_I3 = np.eye(3)


def _column(value: ArrayLike) -> Array:
    return np.array(value, dtype=float).ravel()


def _check_aiding(y_pos: ArrayLike | None, y_vel: ArrayLike | None) -> None:
    if y_vel is not None and y_pos is None:
        raise ValueError("y_vel can only be used together with y_pos")


def _update(P_prd: Array, Cd: Array, Rd: Array, delta_y: Array) -> tuple[Array, Array]:
    """Kalman correction: state error estimate and Joseph form covariance."""
    K = np.linalg.solve((Cd @ P_prd @ Cd.T + Rd).T, (P_prd @ Cd.T).T).T
    IKC = np.eye(P_prd.shape[0]) - K @ Cd
    return K @ delta_y, IKC @ P_prd @ IKC.T + K @ Rd @ K.T


def ins_ahrs(
    x_ins: ArrayLike,
    P_prd: ArrayLike,
    mu: float,
    h: float,
    Qd: ArrayLike,
    Rd: ArrayLike,
    T_acc: float,
    f_imu: ArrayLike,
    y_ahrs: ArrayLike,
    y_pos: ArrayLike | None = None,
    y_vel: ArrayLike | None = None,
) -> tuple[Array, Array]:
    """INS with Euler angles from an AHRS, x = [p, v, b_acc]."""
    _check_aiding(y_pos, y_vel)
    x_ins, P_prd = _column(x_ins), np.array(P_prd, dtype=float)
    p, v, b_acc = x_ins[:3], x_ins[3:6], x_ins[6:9]
    g_n = np.array([0, 0, gravity(mu)])
    R = Rzyx(*_column(y_ahrs))
    f_ins = _column(f_imu) - b_acc

    A = np.block([[_O3, _I3, _O3], [_O3, _O3, -R], [_O3, _O3, -(1 / T_acc) * _I3]])
    Ad = expm(A * h)
    Ed = h * np.block([[_O3, _O3], [-R, _O3], [_O3, _I3]])

    P_hat = P_prd
    if y_pos is not None:
        Cd = np.block([[_I3, _O3, _O3]])
        delta_y = _column(y_pos) - p
        if y_vel is not None:
            Cd = np.vstack((Cd, np.hstack((_O3, _I3, _O3))))
            delta_y = np.concatenate((delta_y, _column(y_vel) - v))
        delta_x, P_hat = _update(P_prd, Cd, np.array(Rd, dtype=float), delta_y)
        p, v, b_acc = p + delta_x[:3], v + delta_x[3:6], b_acc + delta_x[6:9]

    P_prd = Ad @ P_hat @ Ad.T + Ed @ np.array(Qd, dtype=float) @ Ed.T
    a_ins = R @ f_ins + g_n
    p = p + h * v + h**2 / 2 * a_ins
    v = v + h * a_ins
    return np.concatenate((p, v, np.exp(-h / T_acc) * b_acc)), P_prd


def ins_euler(
    x_ins: ArrayLike,
    P_prd: ArrayLike,
    mu: float,
    h: float,
    Qd: ArrayLike,
    Rd: ArrayLike,
    T_acc: float,
    T_ars: float,
    imu_meas: ArrayLike,
    y_psi: float,
    y_pos: ArrayLike | None = None,
    y_vel: ArrayLike | None = None,
) -> tuple[Array, Array]:
    """INS with Euler angle states, x = [p, v, b_acc, theta, b_ars].

    ``imu_meas`` is [f_imu, w_imu] and ``y_psi`` the compass heading. As
    upstream, the heading is only used together with a position measurement.
    """
    _check_aiding(y_pos, y_vel)
    x_ins, P_prd = _column(x_ins), np.array(P_prd, dtype=float)
    p, v, b_acc, theta, b_ars = (x_ins[i : i + 3] for i in range(0, 15, 3))
    g_n = np.array([0, 0, gravity(mu)])
    imu = _column(imu_meas)
    f_imu, w_imu = imu[:3], imu[3:6]
    f_ins = f_imu - b_acc
    w_ins = w_imu - b_ars
    R = Rzyx(*theta)
    T = Tzyx(theta[0], theta[1])
    v01 = np.array([0.0, 0, -1])

    P_hat = P_prd
    if y_pos is not None:
        gravity_row = [_O3, _O3, _O3, Smtrx(R.T @ v01) @ np.linalg.inv(T), _O3]
        rows = [np.hstack((_I3, _O3, _O3, _O3, _O3))]
        delta_y = [_column(y_pos) - p]
        if y_vel is not None:
            rows.append(np.hstack((_O3, _I3, _O3, _O3, _O3)))
            delta_y.append(_column(y_vel) - v)
        compass = np.zeros(15)
        compass[11] = 1
        Cd = np.vstack((*rows, np.hstack(gravity_row), compass))
        delta_y += [f_ins / np.linalg.norm(f_ins) - R.T @ v01, [ssa(y_psi - theta[2])]]
        delta_x, P_hat = _update(
            P_prd, Cd, np.array(Rd, dtype=float), np.concatenate(delta_y)
        )
        p, v, b_acc, theta, b_ars = (
            state + delta_x[3 * i : 3 * i + 3]
            for i, state in enumerate((p, v, b_acc, theta, b_ars))
        )
        R = Rzyx(*theta)
        T = Tzyx(theta[0], theta[1])
        f_ins = f_imu - b_acc
        w_ins = w_imu - b_ars

    # Jacobian of the Euler angle rates with respect to the angles
    phi, th = theta[0], theta[1]
    q, r = w_ins[1], w_ins[2]
    sphi, cphi = np.sin(phi), np.cos(phi)
    tth, secth = np.tan(th), 1 / np.cos(th)
    d_dphi = np.array(
        [
            tth * (cphi * q - sphi * r),
            -sphi * q - cphi * r,
            secth * (cphi * q - sphi * r),
        ]
    )
    d_dtheta = np.array(
        [secth**2 * (sphi * q + cphi * r), 0, secth * tth * (sphi * q + cphi * r)]
    )
    Atheta = np.column_stack((d_dphi, d_dtheta, np.zeros(3)))

    A = np.block(
        [
            [_O3, _I3, _O3, _O3, _O3],
            [_O3, _O3, -R, -R @ Smtrx(f_ins) @ np.linalg.inv(T), _O3],
            [_O3, _O3, -(1 / T_acc) * _I3, _O3, _O3],
            [_O3, _O3, _O3, Atheta, -T],
            [_O3, _O3, _O3, _O3, -(1 / T_ars) * _I3],
        ]
    )
    Ad = expm_taylor(A * h)
    Ed = h * np.block(
        [
            [_O3, _O3, _O3, _O3],
            [-R, _O3, _O3, _O3],
            [_O3, _I3, _O3, _O3],
            [_O3, _O3, -T, _O3],
            [_O3, _O3, _O3, _I3],
        ]
    )
    P_prd = Ad @ P_hat @ Ad.T + Ed @ np.array(Qd, dtype=float) @ Ed.T

    a_ins = R @ f_ins + g_n
    p = p + h * v + 0.5 * h**2 * a_ins
    v = v + h * a_ins
    theta = rk4(lambda angles: Tzyx(angles[0], angles[1]) @ w_ins, h, theta)
    b_acc = np.exp(-h / T_acc) * b_acc
    b_ars = np.exp(-h / T_ars) * b_ars
    return np.concatenate((p, v, b_acc, theta, b_ars)), P_prd


class ins_heave:
    """Vertical motion from pressure and IMU, x = [z, v_z, b_acc_z].

    As upstream, the model matrices are computed from the ``h``, ``T_acc`` and
    ``mu`` of the first call. Create a new object to change them.
    """

    def __init__(self) -> None:
        self.model = None

    def __call__(
        self,
        x_ins: ArrayLike,
        P_prd: ArrayLike,
        h: float,
        Qd: ArrayLike,
        Rd: ArrayLike,
        T_acc: float,
        mu: float,
        rho: float,
        f_imu: ArrayLike,
        phi: float,
        theta: float,
        p_0: float | None = None,
        p: float | None = None,
    ) -> tuple[Array, Array]:
        x_ins, P_prd = _column(x_ins), np.array(P_prd, dtype=float)
        if self.model is None:
            A = np.array([[0, 1, 0], [0, 0, -1], [0, 0, -1 / T_acc]])
            Ed = h * np.array([[0, 0], [-1, 0], [0, 1]])
            self.model = gravity(mu), expm(A * h), Ed
        g, Ad, Ed = self.model
        f = _column(f_imu)
        z, v_z, b_acc = x_ins
        f_D = (
            -f[0] * np.cos(phi) * np.sin(theta)
            + f[1] * np.sin(phi)
            + f[2] * np.cos(phi) * np.cos(theta)
        )

        P_hat = P_prd
        if p is not None:
            Cd = np.array([[1.0, 0, 0]])
            eps = np.array([(p - p_0) / (rho * g) - z])
            delta_x, P_hat = _update(P_prd, Cd, np.atleast_2d(Rd), eps)
            z, v_z, b_acc = x_ins + delta_x

        P_prd = Ad @ P_hat @ Ad.T + Ed @ np.array(Qd, dtype=float) @ Ed.T
        a_z = f_D - b_acc + g
        z = z + h * v_z + h**2 / 2 * a_z
        v_z = v_z + h * a_z
        return np.array([z, v_z, np.exp(-h / T_acc) * b_acc]), P_prd


def _mekf(
    x_ins: ArrayLike,
    P_prd: ArrayLike,
    mu: float,
    h: float,
    Qd: ArrayLike,
    Rd: Mapping,
    T_acc: float,
    T_ars: float,
    f_imu: ArrayLike,
    w_imu: ArrayLike,
    y_pos: ArrayLike | None,
    y_vel: ArrayLike | None,
    attitude: Callable[..., Any],
) -> tuple[Array, Array]:
    """Common part of the two MEKF filters.

    ``attitude(Rq, f_gravity)`` lists their (measurement matrix block, error,
    covariance) for the attitude sensors.
    """
    _check_aiding(y_pos, y_vel)
    x_ins, P_prd = _column(x_ins), np.array(P_prd, dtype=float)
    p, v, b_acc = x_ins[:3], x_ins[3:6], x_ins[6:9]
    q, b_ars = x_ins[9:13], x_ins[13:16]
    pseudo = bool(Rd["pseudoFlag"])
    z_int = x_ins[16] if pseudo else 0.0
    g_n = np.array([0, 0, gravity(mu)])
    Rq = Rquat(q)

    rows, errors, variances = [], [], []
    if y_pos is not None:
        rows.append(np.hstack((_I3, _O3, _O3, _O3, _O3)))
        errors.append(_column(y_pos) - p)
        variances.append(Rd["position"])
    if y_vel is not None:
        rows.append(np.hstack((_O3, _I3, _O3, _O3, _O3)))
        errors.append(_column(y_vel) - v)
        variances.append(Rd["velocity"])
    for row, error, variance in attitude(Rq, f_imu - b_acc):
        rows.append(row)
        errors.append(error)
        variances.append(variance)

    Cd = np.vstack((np.zeros((0, 15)), *rows))
    if pseudo:  # the integrated depth is zero on average at sea level
        Cd = np.hstack((Cd, np.zeros((Cd.shape[0], 1))))
        Cd = np.vstack((Cd, np.append(np.zeros(15), 1)))
        errors.append([-z_int])
        variances.append(Rd["pseudoMeasSeaLevel"])

    P_hat = P_prd
    if errors:
        R_matrix = block_diag(*(np.atleast_2d(value) for value in variances))
        delta_x, P_hat = _update(P_prd, Cd, R_matrix, np.concatenate(errors))
        p = p + delta_x[:3]
        v = v + delta_x[3:6]
        b_acc = b_acc + delta_x[6:9]
        b_ars = b_ars + delta_x[12:15]
        delta_a = delta_x[9:12]
        delta_q = np.append(2, delta_a) / np.sqrt(4 + delta_a @ delta_a)
        if pseudo:
            z_int = z_int + delta_x[15]
        q = quatprod(q, delta_q)
        q = q / np.linalg.norm(q)

    f_ins = f_imu - b_acc
    w_ins = w_imu - b_ars
    Rq = Rquat(q)
    A = np.block(
        [
            [_O3, _I3, _O3, _O3, _O3],
            [_O3, _O3, -Rq, -Rq @ Smtrx(f_ins), _O3],
            [_O3, _O3, -(1 / T_acc) * _I3, _O3, _O3],
            [_O3, _O3, _O3, -Smtrx(w_ins), -_I3],
            [_O3, _O3, _O3, _O3, -(1 / T_ars) * _I3],
        ]
    )
    E = np.block(
        [
            [_O3, _O3, _O3, _O3],
            [-Rq, _O3, _O3, _O3],
            [_O3, _I3, _O3, _O3],
            [_O3, _O3, -_I3, _O3],
            [_O3, _O3, _O3, _I3],
        ]
    )
    if pseudo:
        integrator = np.zeros(16)
        integrator[2] = 1
        A = np.vstack((np.hstack((A, np.zeros((15, 1)))), integrator))
        E = np.vstack((E, np.zeros(12)))
        transition = expm(h * np.block([[A, E], [np.zeros((12, 28))]]))
        Ad = transition[:16, :16]
        last = np.zeros((16, 1))
        last[15] = 1
        # a 13th noise input drives the integrator, so Qd is 13x13
        Ed = np.hstack((transition[:16, 16:], last))
    else:
        Ad = expm(A * h)
        Ed = h * E
    P_prd = Ad @ P_hat @ Ad.T + Ed @ np.array(Qd, dtype=float) @ Ed.T

    a_ins = Rq @ f_ins + g_n
    if pseudo:
        z_int = z_int + h * p[2] + h**2 / 2 * v[2] + h**3 / 6 * a_ins[2]
    p = p + h * v + h**2 / 2 * a_ins
    v = v + h * a_ins
    q = expm(Tquat(w_ins) * h) @ q
    q = q / np.linalg.norm(q)
    x_ins = np.concatenate(
        (p, v, np.exp(-h / T_acc) * b_acc, q, np.exp(-h / T_ars) * b_ars)
    )
    if pseudo:
        x_ins = np.append(x_ins, z_int)
    return x_ins, P_prd


def _gravity_reference(Rd: Mapping, Rq: Array, f_gravity: Array) -> tuple:
    v01 = Rq.T @ np.array([0.0, 0, -1])
    return (
        np.hstack((_O3, _O3, _O3, Smtrx(v01), _O3)),
        f_gravity / np.linalg.norm(f_gravity) - v01,
        Rd["gravityRefVector"],
    )


def ins_mekf(
    x_ins: ArrayLike,
    P_prd: ArrayLike,
    mu: float,
    h: float,
    Qd: ArrayLike,
    Rd: Mapping,
    T_acc: float,
    T_ars: float,
    imu_meas: ArrayLike,
    m_ref: ArrayLike,
    y_pos: ArrayLike | None = None,
    y_vel: ArrayLike | None = None,
) -> tuple[Array, Array]:
    """Quaternion INS with magnetometer, x = [p, v, b_acc, q, b_ars, (z_int)].

    ``imu_meas`` is [f_imu, w_imu] or [f_imu, w_imu, m_imu]. ``Rd`` is a
    dictionary with the fields of the MATLAB structure: ``applicationFlag``,
    ``pseudoFlag`` and the covariances. It is not changed. With ``pseudoFlag``,
    ``Qd`` is 13x13: the last element is the depth integrator noise.
    """
    imu = _column(imu_meas)

    def attitude(Rq: Array, f_gravity: Array) -> list[tuple]:
        if imu.size < 9:
            return []
        v02 = Rq.T @ (_column(m_ref) / np.linalg.norm(m_ref))
        magnetometer = (
            np.hstack((_O3, _O3, _O3, Smtrx(v02), _O3)),
            imu[6:9] / np.linalg.norm(imu[6:9]) - v02,
            Rd["magnetometer"],
        )
        if not Rd["applicationFlag"]:
            return [magnetometer]
        return [magnetometer, _gravity_reference(Rd, Rq, f_gravity)]

    return _mekf(
        x_ins, P_prd, mu, h, Qd, Rd, T_acc, T_ars,
        imu[:3], imu[3:6], y_pos, y_vel, attitude,
    )  # fmt: skip


def ins_mekf_psi(
    x_ins: ArrayLike,
    P_prd: ArrayLike,
    mu: float,
    h: float,
    Qd: ArrayLike,
    Rd: Mapping,
    T_acc: float,
    T_ars: float,
    f_imu: ArrayLike,
    w_imu: ArrayLike,
    y_psi: float | None = None,
    y_pos: ArrayLike | None = None,
    y_vel: ArrayLike | None = None,
) -> tuple[Array, Array]:
    """Quaternion INS with compass heading; see ``ins_mekf``."""

    def attitude(Rq: Array, f_gravity: Array) -> list[tuple]:
        sensors = []
        if y_psi is not None and np.size(y_psi):
            c_psi = np.array([0, Rq[2, 1], Rq[2, 2]]) / (Rq[2, 1] ** 2 + Rq[2, 2] ** 2)
            row = np.concatenate((np.zeros(9), c_psi, np.zeros(3)))[None, :]
            error = ssa(y_psi - np.arctan2(Rq[1, 0], Rq[0, 0]))
            sensors.append((row, np.ravel(error), Rd["compass"]))
        if Rd["applicationFlag"]:
            sensors.append(_gravity_reference(Rd, Rq, f_gravity))
        return sensors

    return _mekf(
        x_ins, P_prd, mu, h, Qd, Rd, T_acc, T_ars,
        _column(f_imu), _column(w_imu), y_pos, y_vel, attitude,
    )  # fmt: skip
