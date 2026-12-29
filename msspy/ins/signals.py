"""Simulated IMU measurements, ported from MSS ``INS/functions/insSignal.m``."""

from collections.abc import Callable
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .._simulation import RandomSource
from ..library.constants import mssConstants
from ..library.kinematics import Rzyx, Tzyx
from ..library.numerical_methods import rk4
from .functions import gravity

Array = NDArray[np.float64]


def _true_signals(signalNo: int) -> tuple[Callable[..., Any], Callable[..., Any]]:
    """Specific force (without gravity) and angular rate as functions of time."""
    sin, cos = np.sin, np.cos
    if signalNo == 1:
        return (
            lambda t: np.array(
                [0.1 * sin(0.1 * t), 0.01 * cos(0.1 * t), 0.05 * sin(0.05 * t)]
            ),
            lambda t: np.array(
                [0.03 * cos(0.2 * t), -0.02 * sin(0.1 * t), 0.01 * sin(0.05 * t)]
            ),
        )
    if signalNo == 2:
        return (
            lambda t: np.array(
                [
                    0.2 * sin(0.07 * t + 0.5) + 0.05 * sin(0.2 * t),
                    0.1 * cos(0.1 * t) + 0.02 * cos(0.3 * t + 0.3),
                    0.15 * sin(0.05 * t + 1.0) + 0.03 * cos(0.2 * t),
                ]
            ),
            lambda t: np.array(
                [
                    0.05 * sin(0.3 * t) + 0.01 * cos(0.1 * t + 0.7),
                    0.04 * cos(0.2 * t + 1.2),
                    0.03 * sin(0.15 * t + 0.4),
                ]
            ),
        )
    raise ValueError("signalNo must be 1 or 2")


def insSignal(
    x: ArrayLike,
    h: float,
    t_k: float,
    mu: float,
    m_ref: ArrayLike,
    signalNo: int = 1,
    *,
    rng: RandomSource | None = None,
) -> tuple[Array, Array, Array, Array]:
    """Advance the true state and return ``(x, f_imu, w_imu, m_imu)``.

    ``x = [p, v, b_acc, theta, b_ars]``. Pass the same ``rng`` to every call of
    a simulation, for repeatable results.

    MATLAB documentation
    --------------------
    From ``INS/functions/insSignal.m``:

    The function implements an INS signal generator for testing of Inertial
    Navigation Systems (INS).

    Syntax:
      [x, f_imu, w_imu, m_imu] = insSignal(x, h, t_k, mu, m_ref)
      [x, f_imu, w_imu, m_imu] = insSignal( ...
          x, h, t_k, mu, m_ref, signalNo)

    Inputs:
      x[k]     : A 15-element signal vector structured as follows:
                 p^n       - NED position vector, 3 elements
                 v^n       - NED velocity vector, 3 elements
                 b_acc^b   - Accelerometer bias in BODY, 3 elements
                 Theta     - Euler angles (phi, theta, psi), 3 elements
                 b_ars^b   - ARS bias in BODY, 3 elements
      h        : Sampling time [s]
      t_k      : Current time [s]
      mu       : Latitude [rad], see magneticField.m
      m_ref    : Reference magnetic field vector expressed in NED
      signalNo : Test-signal selector:
                 1 - Constant IMU biases
                 2 - Slowly varying Gauss--Markov IMU biases

    Outputs:
      x[k+1]     : Propagated signal vector, 15 elements
      f_imu[k+1] : IMU specific force in BODY [m/s^2]
      w_imu[k+1] : IMU angular rate in BODY [rad/s]
      m_imu[k+1] : IMU magnetic field in BODY [nT]

    Original author:
      Thor I. Fossen
    Date:
      2020-04-28
    Revisions:
      2024-08-23: New improved version of the signal generator.
      2026-07-14: Added slowly varying Gauss--Markov biases for test signal 2.
    """
    rng = np.random.default_rng() if rng is None else rng
    f_true, w_true = _true_signals(signalNo)
    x = np.array(x, dtype=float).ravel()
    T_acc = T_ars = 300
    sigma_b_acc = 20e-6 * mssConstants().g
    sigma_b_ars = np.deg2rad(8 / 3600)
    g_n = np.array([0, 0, gravity(mu)])

    def specific_force(t: float, state: Array) -> Array:
        return f_true(t) - Rzyx(*state[9:12]).T @ g_n

    def dynamics(state: Array, t: float) -> Array:
        acceleration = Rzyx(*state[9:12]) @ specific_force(t, state) + g_n
        angle_rate = Tzyx(state[9], state[10]) @ w_true(t)
        return np.concatenate(
            (state[3:6], acceleration, np.zeros(3), angle_rate, np.zeros(3))
        )

    x = rk4(dynamics, h, x, t_k)
    if signalNo == 2:  # Gauss-Markov biases
        for start, T, sigma in ((6, T_acc, sigma_b_acc), (12, T_ars, sigma_b_ars)):
            alpha = np.exp(-h / T)
            x[start : start + 3] = alpha * x[start : start + 3] + sigma * np.sqrt(
                1 - alpha**2
            ) * rng.standard_normal(3)

    w1 = 0.005 * rng.standard_normal(3)
    w2 = 0.005 * rng.standard_normal(3)
    f_imu = specific_force(t_k + h, x) + x[6:9] + w1
    w_imu = w_true(t_k + h) + x[12:15] + w2
    m_imu = Rzyx(*x[9:12]).T @ np.ravel(m_ref) + 0.005 * rng.standard_normal(3)
    return x, f_imu, w_imu, m_imu
