"""Standard maneuvering tests ported from MSS ``LIBRARY/maneuvering``.

``ship(x, ui)`` is a model returning ``(xdot, U, ...)``, such as
``craft.ship.mariner``. The plots and printouts of MATLAB are left out; angles
in the results are in degrees.
"""

import math
from collections.abc import Callable, Sequence
from typing import Any, NamedTuple

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .numerical_methods import euler2

Array = NDArray[np.float64]


class Maneuver(NamedTuple):
    t: Array
    u: Array
    v: Array
    r: Array  # deg/s
    x: Array
    y: Array
    psi: Array  # deg
    U: Array


class Maneuver6dof(NamedTuple):
    t: Array
    states: Array  # (samples, 12): nu and eta, in SI units and radians
    U: Array
    delta_c: Array  # rad


def _round(value: float) -> int:
    """MATLAB rounding of a nonnegative number."""
    return math.floor(value + 0.5)


def _samples(t_final: float, t_rudderexecute: float, h: float) -> int:
    if t_final < t_rudderexecute:
        raise ValueError("t_final must be larger than t_rudderexecute")
    return _round(t_final / h) + 1


def _simulate(
    model: Callable[..., Any],
    x: ArrayLike,
    ui: ArrayLike,
    samples: int,
    h: float,
    rudder: Callable[..., Any],
) -> tuple[Array, Array, Array, Array]:
    """Euler integration with the first control set by ``rudder(time, x, last)``."""
    x = np.array(x, dtype=float).ravel()
    u_model = np.array(ui, dtype=float).ravel()
    t, states = np.empty(samples), np.empty((samples, x.size))
    U, commands = np.empty(samples), np.empty(samples)
    for i in range(samples):
        t[i] = i * h
        u_model[0] = rudder(t[i], x, u_model[0])
        xdot, speed, *_ = model(x, u_model.copy())
        states[i], U[i], commands[i] = x, speed, u_model[0]
        x = euler2(xdot, x, h)
    return t, states, U, commands


def _horizontal(t: Array, states: Array, U: Array) -> Maneuver:
    u, v, r, x, y, psi = states[:, :6].T
    return Maneuver(t, u, v, np.rad2deg(r), x, y, np.rad2deg(psi), U)


def turncircle(
    ship: Callable[..., Any],
    x: ArrayLike,
    ui: ArrayLike,
    t_final: float,
    t_rudderexecute: float,
    h: float,
) -> Maneuver:
    """Turning circle with the rudder command ``ui[0]`` from ``t_rudderexecute``."""
    samples = _samples(t_final, t_rudderexecute, h)
    delta = np.ravel(ui)[0]

    def rudder(time: float, state: Array, last: float) -> float:
        return 0.0 if _round(time) < t_rudderexecute else delta

    t, states, U, _ = _simulate(ship, x, ui, samples, h, rudder)
    return _horizontal(t, states, U)


def _zigzag_rudder(
    t_rudderexecute: float, maneuver: Sequence[float], psi_index: int, r_index: int
) -> Callable[..., Any]:
    amplitude, heading = np.deg2rad(maneuver[0]), maneuver[1]

    def rudder(time: float, state: Array, last: float) -> float:
        psi, r = np.rad2deg(state[psi_index]), state[r_index]
        if _round(time) == t_rudderexecute:
            last = amplitude
        if _round(time) > t_rudderexecute:
            if psi >= heading and r > 0:
                last = -amplitude
            elif psi <= -heading and r < 0:
                last = amplitude
        return last

    return rudder


def zigzag(
    ship: Callable[..., Any],
    x: ArrayLike,
    ui: ArrayLike,
    t_final: float,
    t_rudderexecute: float,
    h: float,
    maneuver: ArrayLike = (20, 20),
) -> Maneuver:
    """Zigzag test; ``maneuver`` is (rudder angle, heading) in degrees."""
    return _zigzag_with_rudder(ship, x, ui, t_final, t_rudderexecute, h, maneuver)[0]


def _zigzag_with_rudder(
    ship: Callable[..., Any],
    x: ArrayLike,
    ui: ArrayLike,
    t_final: float,
    t_rudderexecute: float,
    h: float,
    maneuver: ArrayLike,
) -> tuple[Maneuver, Array]:
    """``zigzag`` and the rudder command (rad) that MATLAB also plots."""
    samples = _samples(t_final, t_rudderexecute, h)
    rudder = _zigzag_rudder(t_rudderexecute, maneuver, 5, 2)
    t, states, U, delta_c = _simulate(ship, x, ui, samples, h, rudder)
    return _horizontal(t, states, U), delta_c


def zigzag6dof(
    vehicle: Callable[..., Any],
    x: ArrayLike,
    ui: ArrayLike,
    t_final: float,
    t_rudderexecute: float,
    h: float,
    maneuver: ArrayLike = (20, 20),
) -> Maneuver6dof:
    """Zigzag test of a 12-state vehicle. MATLAB only plots these results."""
    samples = _samples(t_final, t_rudderexecute, h)
    rudder = _zigzag_rudder(t_rudderexecute, maneuver, 11, 5)
    t, states, U, delta_c = _simulate(vehicle, x, ui, samples, h, rudder)
    return Maneuver6dof(t, states[:, :12], U, delta_c)


def pullout(
    ship: Callable[..., Any], x: ArrayLike, ui: ArrayLike, h: float
) -> tuple[Array, Array, Array]:
    """Pullout test, 600 s with rudder then 600 s without, to both sides.

    Return ``(t, r1, r2)`` with the yaw rates in deg/s.
    """
    T = 600
    samples = _round(2 * T / h) + 1
    delta = np.ravel(ui)[0]

    def rudder(sign: float) -> Callable[..., Any]:
        return lambda time, state, last: sign * delta if _round(time) < T else 0.0

    t, first, _, _ = _simulate(ship, x, ui, samples, h, rudder(1))
    _, second, _, _ = _simulate(ship, x, ui, samples, h, rudder(-1))
    return t, np.rad2deg(first[:, 2]), np.rad2deg(second[:, 2])
