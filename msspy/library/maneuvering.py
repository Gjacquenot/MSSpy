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
    """Turning circle with the rudder command ``ui[0]`` from ``t_rudderexecute``.

    MATLAB documentation
    --------------------
    From ``LIBRARY/maneuvering/turncircle.m``:

    TURNCIRCLE  [t,u,v,r,x,y,psi,U] = turncircle(ship,x,ui,t_final,t_rudderexecute,h)
    computes the turning circle maneuvering indexes, see ExTurnCircle.m

    Inputs:
     'ship':          Ship model, compatible with the models under /MSS/VESSELS/
     x:               Initial state vector for ship model
     ui:              ui = [delta,:] where delta is the rudder command at
                      time = t_rudderexecute
     t_final:         Final simulation time
     t_rudderexecute: Time control input is activated
     h:               Sampling time

    Outputs:
     t:               Time vector
     u,v,r,x,y,psi,U: Time series

    Original author: Thor I. Fossen
    Date:      18 Jul 2001
    Revisions:
      25 Nov 2002 - Expression for Nrudder was corrected, included
                    plots for rudder execute, 90 deg heading angle
    """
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
    """Zigzag test; ``maneuver`` is (rudder angle, heading) in degrees.

    MATLAB documentation
    --------------------
    From ``LIBRARY/maneuvering/zigzag.m``:

    [t,u,v,r,x,y,psi,U] = zigzag(ship,x,ui,t_final,t_rudderexecute,h,maneuver)
    performs the zigzag maneuver, see exZigzag.m

    Inputs:
    'ship':          ship model. Compatible with the models under MSS/VESSELS/
    x:               initial state vector for ship model
    ui:              [delta,:] where delta=0 and the other values are nonzero if any
    t_final:         final simulation time
    t_rudderexecute: time for which control input is activated
    h:               sampling time
    maneuver          [rudder angle, heading angle]. Default 20-20 deg, i.e.
                     maneuver = [20, 20] rudder is changed to maneuver(1) when
                     heading angle is larger than maneuver(2)

    Outputs:
    t               : time vector
    u,v,r,x,y,psi,U : time series

    Original author: Thor I. Fossen
    Date:      22th July 2001
    Revisions:
      15th July 2002 - Switching logic has been modified to handle
                       arbitrarily maneuvers
    """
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
    """Zigzag test of a 12-state vehicle. MATLAB only plots these results.

    MATLAB documentation
    --------------------
    From ``LIBRARY/maneuvering/zigzag6dof.m``:

    zigzag6dof(vehicle,x,ui,t_final,t_rudderexecute,h,maneuver) performs the
    zigzag maneuver for 6-DOF models, see exZigZag.m

    Inputs:
    'vehicle':       vehicle model. Compatible with the Remus 100 AUV located
                     under MSS/VESSELS/
    x:               initial state vector for vehicle model
    ui:              [delta,:] where delta=0 and the other values are nonzero if any
    t_final:         final simulation time
    t_rudderexecute: time for which control input is activated
    h:               sampling time
    maneuver         [rudder angle, heading angle]. Default 20-20 deg, i.e.
                     maneuver = [20, 20] rudder is changed to maneuver(1) when
                     the heading angle is larger than maneuver(2)

    Original author: Thor I. Fossen
    Date:            18 Nov 2023
    Revisions:
    """
    samples = _samples(t_final, t_rudderexecute, h)
    rudder = _zigzag_rudder(t_rudderexecute, maneuver, 11, 5)
    t, states, U, delta_c = _simulate(vehicle, x, ui, samples, h, rudder)
    return Maneuver6dof(t, states[:, :12], U, delta_c)


def pullout(
    ship: Callable[..., Any], x: ArrayLike, ui: ArrayLike, h: float
) -> tuple[Array, Array, Array]:
    """Pullout test, 600 s with rudder then 600 s without, to both sides.

    Return ``(t, r1, r2)`` with the yaw rates in deg/s.

    MATLAB documentation
    --------------------
    From ``LIBRARY/maneuvering/pullout.m``:

    PULLOUT  [t,r1,r2] = pullout(ship,x,ui,h)

    Usage:
      Pullout maneuver for a ship : see exPullout.m

    Inputs :
      'ship'  : Ship model. Compatible with the models under MSS/VESSEL/
      x       : Initial state vector for ship model
      ui = [delta,:] where delta is the rudder command at time = t_rudderexecute
      h       : Sampling time

    Outputs :
    t         : Time vector
    r1,r2 =   : Yaw rates for positive and negative pullouts

    Original author: Thor I. Fossen
    Date:     25th July 2001
    Revisions:
    """
    T = 600
    samples = _round(2 * T / h) + 1
    delta = np.ravel(ui)[0]

    def rudder(sign: float) -> Callable[..., Any]:
        return lambda time, state, last: sign * delta if _round(time) < T else 0.0

    t, first, _, _ = _simulate(ship, x, ui, samples, h, rudder(1))
    _, second, _, _ = _simulate(ship, x, ui, samples, h, rudder(-1))
    return t, np.rad2deg(first[:, 2]), np.rad2deg(second[:, 2])
