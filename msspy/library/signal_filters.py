"""Signal filters ported from MSS ``LIBRARY/signalFilters``.

``makeIntegrator`` and ``makeLowPass`` return a function that keeps its own state.
"""

from collections.abc import Callable

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .numerical_methods import rk4

Array = NDArray[np.float64]


def _frequencies(w_n: ArrayLike) -> Array:
    """Accept a scalar, a vector or a diagonal matrix of frequencies."""
    w_n = np.asarray(w_n, dtype=float)
    return np.diag(w_n) if w_n.ndim == 2 else w_n


def lowPassFilter(
    xf: ArrayLike, u: ArrayLike, w_n: ArrayLike, h: float
) -> tuple[Array, Array]:
    """First-order low-pass filter. Return ``(xf_next, y)``."""
    xf = np.asarray(xf, dtype=float)
    phi = np.exp(-h * _frequencies(w_n))
    return phi * xf + (1 - phi) * np.asarray(u, dtype=float), xf


def highPassFilter(
    xf: ArrayLike, u: ArrayLike, w_n: ArrayLike, h: float
) -> tuple[Array, Array]:
    """First-order high-pass filter. Return ``(xf_next, y)``."""
    xf = np.asarray(xf, dtype=float)
    u = np.asarray(u, dtype=float)
    phi = np.exp(-h * _frequencies(w_n))
    return phi * xf + (1 - phi) * u, u - xf


def makeIntegrator(h: float, x0: ArrayLike = 0.0) -> Callable[[ArrayLike], Array]:
    """Return a forward Euler integrator ``update(u) -> y``."""
    x = np.atleast_1d(np.asarray(x0, dtype=float)).ravel()

    def update(u: ArrayLike) -> Array:
        nonlocal x
        u = np.atleast_1d(np.asarray(u, dtype=float)).ravel()
        if u.size != x.size:
            raise ValueError("The input and integral state must have the same size")
        y = x
        x = x + h * u
        return y

    return update


def makeLowPass(
    w_f: ArrayLike, h: float, x0: ArrayLike | None = None
) -> Callable[[ArrayLike], Array]:
    """Return a first-order low-pass filter ``update(u) -> y``."""
    w_f = np.atleast_1d(np.asarray(w_f, dtype=float)).ravel()
    if x0 is None:
        x = np.zeros_like(w_f)
    else:
        x = np.atleast_1d(np.asarray(x0, dtype=float)).ravel()
    phi = np.exp(-h * w_f)

    def update(u: ArrayLike) -> Array:
        nonlocal x
        y = x
        x = phi * x + (1 - phi) * np.atleast_1d(np.asarray(u, dtype=float)).ravel()
        return y

    return update


def notchFilter(
    xf: ArrayLike,
    u: float,
    w_0: float,
    zeta: float,
    h: float,
    method: str = "RK4",
) -> tuple[Array, float]:
    """Second-order notch filter. Return ``(xf_next, y)``.

    The state ``xf`` has 2 elements for "RK4" and 4 elements for "IIR"
    (``[u[n-1], u[n-2], y[n-1], y[n-2]]``).
    """
    xf = np.asarray(xf, dtype=float).ravel()

    if method == "RK4":
        A = np.array([[-2 * w_0, -(w_0**2)], [1.0, 0.0]])
        B = np.array([1.0, 0.0])
        C = np.array([2 * w_0 * (zeta - 1), 0.0])
        y = C @ xf + u
        return rk4(lambda x: A @ x + B * u, h, xf), float(y)

    if method == "IIR":
        r = np.exp(-zeta * w_0 * h)
        gain = r + (1 - r) ** 2 / (4 * np.sin(w_0 * h / 2) ** 2)
        x_prev, x_prev2, y_prev, y_prev2 = xf
        y = (
            gain * u
            - 2 * gain * np.cos(w_0 * h) * x_prev
            + gain * x_prev2
            + 2 * r * np.cos(w_0 * h) * y_prev
            - r * r * y_prev2
        )
        return np.array([u, x_prev, y, y_prev]), float(y)

    raise ValueError("Invalid method: choose 'RK4' or 'IIR'")


def sawToothWave(t: ArrayLike) -> Array:
    """Return a symmetric sawtooth wave with period 2 pi and range [-1, 1]."""
    phase = np.mod(np.asarray(t, dtype=float), 2 * np.pi)
    return np.where(
        phase < np.pi, phase / np.pi * 2 - 1, -(phase - np.pi) / np.pi * 2 + 1
    )


def waveFreqObserver(
    x: ArrayLike, y: float, w_f: float, K_f: float, h: float
) -> tuple[Array, float]:
    """Estimate the wave encounter frequency. Return ``(x_next, omega_e)``."""
    x = np.asarray(x, dtype=float).ravel()[:3]
    omega_e = max(0.4, np.sqrt(abs(x[2])))  # 0.4 rad/s is the lowest estimate

    def observer(x: Array) -> Array:
        x2_dot = w_f**2 * (y - x[0]) - 2 * w_f * x[1]
        return np.array([x[1], x2_dot, K_f * x[0] * (x2_dot - x[2] * x[0])])

    return rk4(observer, h, x), float(omega_e)
