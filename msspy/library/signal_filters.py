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
    """First-order low-pass filter. Return ``(xf_next, y)``.

    MATLAB documentation
    --------------------
    From ``LIBRARY/signalFilters/lowPassFilter.m``:

    This function implements a first-order low-pass filter using exact
    discretization. The filter smooths the input signal u[k] and updates
    the filtered output y[k] based on the natural frequencies w_n and the
    sampling time h. This version supports both scalar and vector inputs.
    The filter transfer function is:

       h_lowPass(s) = w_n / (s + w_n)

    Inputs:
      xf   - The previous filtered value (scalar or vector).
      u    - The current input value to be filtered (scalar or vector).
      w_n  - The natural frequencies of the low-pass filter (vector or
             diagonal matrix). If scalar, all filter frequencies are equal.
      h    - The sampling time in seconds (scalar).

    Output:
      xf_next - Propagated filter state at time k+1 (scalar or vector)
      y       - Filtered output at time k (scalar or vector)

    Original author: Thor I. Fossen
    Date: 2024-04-26
    Revisions:
    """
    xf = np.asarray(xf, dtype=float)
    phi = np.exp(-h * _frequencies(w_n))
    return phi * xf + (1 - phi) * np.asarray(u, dtype=float), xf


def highPassFilter(
    xf: ArrayLike, u: ArrayLike, w_n: ArrayLike, h: float
) -> tuple[Array, Array]:
    """First-order high-pass filter. Return ``(xf_next, y)``.

    MATLAB documentation
    --------------------
    From ``LIBRARY/signalFilters/highPassFilter.m``:

    This function implements a first-order high-pass filter using exact
    discretization. The filter smooths the input signal u[k] and updates
    the filtered output y[k] based on the natural frequencies w_n and the
    sampling time h. This version supports both scalar and vector inputs.
    The filter transfer function is:

       h_highPass(s) = s / (s + w_n)

    Inputs:
      xf   - The previous filtered value (scalar or vector).
      u    - The current input value to be filtered (scalar or vector).
      w_n  - The natural frequencies of the high-pass filter (vector or
             diagonal matrix). If scalar, all filter frequencies are equal.
      h    - The sampling time in seconds (scalar).

    Output:
      xf_next - Propagated filter state at time k+1 (scalar or vector)
      y       - Filtered output at time k (scalar or vector)

    Original author: Thor I. Fossen
    Date: 2024-04-26
    Revisions:
    """
    xf = np.asarray(xf, dtype=float)
    u = np.asarray(u, dtype=float)
    phi = np.exp(-h * _frequencies(w_n))
    return phi * xf + (1 - phi) * u, u - xf


def makeIntegrator(h: float, x0: ArrayLike = 0.0) -> Callable[[ArrayLike], Array]:
    """Return a forward Euler integrator ``update(u) -> y``.

    MATLAB documentation
    --------------------
    From ``LIBRARY/signalFilters/makeIntegrator.m``:

    makeIntegrator creates a discrete-time integrator OBJECT implemented using
    a nested function. The internal state is stored by the returned function
    handle and updated automatically at each call.

        xdot = u

    Discretized using forward Euler integration:

        x[k+1] = x[k] + h * u[k]

    Usage:
      I.z = makeIntegrator(h);               % Scalar zero initial state
      I.z = makeIntegrator(h, zeros(3,1));   % Vector initial state
      z_int = I.z(error);                    % Integral state at time k

    Inputs:
      h  - Sampling time (s)
      x0 - Optional scalar or vector initial state; default 0

    Output:
      I  - Stateful integrator function handle

    Original author: Thor I. Fossen
    Date: 2026-10-03
    Revisions:
    """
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
    """Return a first-order low-pass filter ``update(u) -> y``.

    MATLAB documentation
    --------------------
    From ``LIBRARY/signalFilters/makeLowPass.m``:

    makeLowPass creates a first-order low-pass filter OBJECT implemented using
    a nested function. The internal filter state is stored inside the function
    handle and updated automatically at each call.

        T_f * xdot + x = u    with   w_f = 1 / T_f

    Discretized exactly:

        x[k+1] = exp(-w_f h) * x[k] + (1 - exp(-w_f h)) * u[k]

    Usage:
      LP.psi = makeLowPass(w_f, h);          % Zero initial state
      LP.psi = makeLowPass(w_f, h, psi0);    % Initial state psi0
      psi_lowpass = LP.psi(eta(6));          % Filtered yaw angle at time k

    The internal filter state x is persistent inside the nested function.

    Original author: Thor I. Fossen
    Date: 2026-12-06
    Revisions:
      2026-09-04: Added optional initial state x0
    """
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

    MATLAB documentation
    --------------------
    From ``LIBRARY/signalFilters/notchFilter.m``:

    Notch filters can be applied to Inertial Navigation System (INS) measurements
    to remove the first-order wave-induced motions (wave filtering). This function
    implements a 2nd-order notch filter using either:
      - A second-order notch filter discretized using the RK4 method.
      - A direct IIR filter implementation using difference equations.

    The RK4 option implements the continuous-time transfer function:

       h_notch(s) = (s^2 + 2*zeta*w_0*s+ w_0^2) / (s^2 + 2*w_0*s + w_0^2)

    The IIR option is a different discrete-time notch, with zeros at
    exp(+/-1i*w_0*h) and pole radius exp(-zeta*w_0*h). It is not a
    discretization of h_notch(s). Both options have unity DC gain.

    Inputs:
      xf          - Current state (2x1 vector for RK4, 4x1 for IIR)
      u           - Input signal to be filtered (scalar)
      w_0         - Notch frequency (from FFT or waveFreqObserver.m)
      zeta        - Damping factor, typical value for a narrow notch is 0.01 to 0.1
                    for the second-order filter, while the IIR can use 0.5.
      h           - Sampling time
      method      - 'RK4' (default) or 'IIR'

    Outputs:
      xf_next     - Propagated filter state at time k+1
      y           - Filtered output at time k

    Example usage:
      exINSwaveFilter.m
      exPassiveWavefilterAutopilot.m (RK4 gyro wave filtering)

    Original author: Thor I. Fossen
    Date: 2024-11-27
    Revision:
      2025-02-11 : Added option for IIR notch filter
      2026-10-25 : Normalized the IIR coefficients to give unity DC gain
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
    """Return a symmetric sawtooth wave with period 2 pi and range [-1, 1].

    MATLAB documentation
    --------------------
    From ``LIBRARY/signalFilters/sawToothWave.m``:

    The function generates a sawtooth wave signal which can be used for testing.

    Inputs:
      t - time vector

    Inputs:
      y - sawtooth signal vector

    Original author: Thor I. Fossen
    Date: 2025-03-03
    Revision:
    """
    phase = np.mod(np.asarray(t, dtype=float), 2 * np.pi)
    return np.where(
        phase < np.pi, phase / np.pi * 2 - 1, -(phase - np.pi) / np.pi * 2 + 1
    )


def waveFreqObserver(
    x: ArrayLike, y: float, w_f: float, K_f: float, h: float
) -> tuple[Array, float]:
    """Estimate the wave encounter frequency. Return ``(x_next, omega_e)``.

    MATLAB documentation
    --------------------
    From ``LIBRARY/signalFilters/waveFreqObserver.m``:

    waveFreqObserver estimates the wave encounter frequency omega_e using the
    nonlinear observer of Belleter, Galeazzi and Fossen (2015). This is a
    signal-based approach where the wave-induced disturbances are assumed to have
    a dominating (peak) frequency, which is observed for fully developed seas.
    The nonlinear observer is given by the differential equations:

      x1_dot = x2
      x2_dot = w_f^2 * (y - x1) - 2 * w_f * x2
      theta_w_dot = K(A) * x1 * (x2_dot - theta_w * x1)

    The encounter frequency estimate omega_e is implicitly given by
    theta_w = -omega_e^2.

    Inputs:
      x     - Current state vector (3x1 vector), initial value [0; 0; 0.5^2]
      y     - Motion measurement with wave-induced disturbance (scalar)
      w_f   - Filter natural frequency, larger than the encounter frequency w_e
      K_f   - Observer gain
      h     - Sampling time

    Outputs:
      x_next  - Propagated state vector at time k+1 (5x1 vector)
      omega_e - Estimate of the wave encounter frequency at time k

    Example usage:
      exWaveFreqObserver.m

    Reference:
      D. J. Belleter, R. Galeazzi and T. I. Fossen (2015). Experimental Verification
      of a Globally Exponentially Stable Nonlinear Wave Encounter Frequency
      Estimator. Ocean Engineering 97(15), 48-56.

    Original author: Thor I. Fossen
    Date: 2024-12-01
    Revision:
    """
    x = np.asarray(x, dtype=float).ravel()[:3]
    omega_e = max(0.4, np.sqrt(abs(x[2])))  # 0.4 rad/s is the lowest estimate

    def observer(x: Array) -> Array:
        x2_dot = w_f**2 * (y - x[0]) - 2 * w_f * x[1]
        return np.array([x[1], x2_dot, K_f * x[0] * (x2_dot - x[2] * x[0])])

    return rk4(observer, h, x), float(omega_e)
