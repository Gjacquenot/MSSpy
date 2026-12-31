"""Numerical methods ported from MSS ``LIBRARY/numericalMethods``."""

import math
from collections.abc import Callable
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

Array = NDArray[np.float64]


def euler2(xdot: ArrayLike, x: ArrayLike, h: float) -> Array:
    """Return the next state by forward Euler integration.

    MATLAB documentation
    --------------------
    From ``LIBRARY/numericalMethods/euler2.m``:

    EULER2  Integrate a system of ordinary differential equations using
          Euler's 2nd-order method.

    xnext = euler2(xdot,x,h)

    xdot  - dx/dt(k) = f(x(k)
    x     - x(k)
    xnext - x(k+1)
    h     - step size

    Original author: Thor I. Fossen
    Date:     14th June 2001
    Revisions:
    """
    return np.asarray(x, dtype=float) + h * np.asarray(xdot, dtype=float)


def rk4(Function: Callable[..., Any], h: float, x: ArrayLike, *args: Any) -> Array:
    """Return the next state of ``x_dot = Function(x, *args)`` using Runge-Kutta 4.

    MATLAB documentation
    --------------------
    From ``LIBRARY/numericalMethods/rk4.m``:

    RK4 integration

    Inputs:
      Function - handle to the dynamics function: xdot = Function(x, varargin)
      h - sampling time in seconds
      x - current state vector x[k]
      varargin - additional parameters including the current input vector

    Outputs:
      x - updated state vector x[k+1]

    Example usage:

      Vehicle dynamics:
         x = [ u v w p q r x y z phi theta psi ]'
         xdot = otter(x, n, mp, rp, V_c, beta_c)
      RK4:
         x = rk4(@otter, h, x, n,mp,rp,V_c,beta_c)

    Original author: Thor I. Fossen
    Date:      2024-07-09
    Revisions:
    """
    x = np.asarray(x, dtype=float)
    k1 = np.asarray(Function(x, *args))
    k2 = np.asarray(Function(x + 0.5 * h * k1, *args))
    k3 = np.asarray(Function(x + 0.5 * h * k2, *args))
    k4 = np.asarray(Function(x + h * k3, *args))
    return x + (h / 6) * (k1 + 2 * k2 + 2 * k3 + k4)


def invQR(A: ArrayLike) -> Array:
    """Return the inverse of ``A`` from its QR factorization.

    MATLAB documentation
    --------------------
    From ``LIBRARY/numericalMethods/invQR.m``:

    The function Ainv = invQR(A) computes the matrix inverse of a strictly
    positive matrix (A > 0) or positive definite matrix (A = A' > 0) using QR
    matrix inversion.

    Inputs:
      A     : Strictly positive (A > 0) or positive definite matrix (A = A' > 0)

    Outputs:
      Ainv  : Inverse of the matrix A

    Method:
      The function utilizes the QR decomposition method to compute the inverse.
      QR decomposition is preferred in this case due to its numerical stability
      over other methods, particularly for matrices that may not be perfectly
      conditioned. The steps are as follows:
        1. Perform QR decomposition on the matrix A.
        2. Use the decomposition to compute the inverse of A.
      The QR decomposition factorizes matrix A into an orthogonal matrix Q and
      an upper triangular matrix R such that A = Q*R. Using the permutation
      matrix P, we can represent the inverse of A in a numerically stable way.

    Original author: Thor I. Fossen
    Date: 2024-07-31
    Revisions:
    """
    A = np.asarray(A, dtype=float)
    if np.linalg.matrix_rank(A) < A.shape[0]:
        raise ValueError("The matrix is near-singular and not invertible")
    Q, R = np.linalg.qr(A)
    return np.linalg.solve(R, Q.T)


def expm_squaresPade(A: ArrayLike) -> Array:
    """Return the matrix exponential by scaling and squaring a (6, 6) Pade form.

    MATLAB documentation
    --------------------
    From ``LIBRARY/numericalMethods/expm_squaresPade.m``:

    The function computes the matrix exponential using the "Scaling and Squaring
    method with Pade Approximants", which is the recommended method by Moler and
    Loan (2003). It serves as a replacement for the built-in expm function,
    particularly in environments where a custom implementation is required.

    Inputs:
      A - A square matrix of size n x n, for which the matrix exponential is
          to be computed.

    Outputs:
      E - The matrix exponential of A.

    Example: Matrix exponential of A
      A = [0 1; -1 0];
      E = expm_squaresPade(A);

    Example: INS unit quaternion propagation:
      q_ins = expm_squaresPade( Tquat(w_ins) * h ) * q_ins; % Exact discretization
      q_ins = q_ins / norm(q_ins);                          % Normalization

    Reference:
      C. Moler and C. V. Loan (2003). Nineteen Dubious Ways to Compute the
      Exponential of a Matrix, Twenty-Five Years Later. SIAM REVIEW, Vol. 45, No. 1.

    Original author: Thor I. Fossen
    Date: 2024-08-28
    Revisions:
    """
    A = np.asarray(A, dtype=float)
    norm = np.linalg.norm(A, np.inf)
    squarings = max(0, math.ceil(math.log2(norm)) + 1) if norm > 0 else 0
    A = A / 2**squarings

    degree = 6
    identity = np.eye(A.shape[0])
    N = identity.copy()
    D = identity.copy()
    X = A
    c = 1.0
    for k in range(1, degree + 1):
        c *= (degree + 1 - k) / (k * (2 * degree + 1 - k))
        N = N + c * X
        D = D + c * (-1) ** k * X
        X = A @ X

    E = np.linalg.solve(D.T, N.T).T  # N / D
    for _ in range(squarings):
        E = E @ E
    return E


def expm_taylor(A: ArrayLike) -> Array:
    """Return the matrix exponential by a truncated Taylor series.

    MATLAB documentation
    --------------------
    From ``LIBRARY/numericalMethods/expm_taylor.m``:

    The function computes the matrix exponential using a truncated Taylor series
    expansion. The function computes the matrix exponential by summing the terms of
    the Taylor series until the norm of the term being added is smaller than a
    tolerance (1e-6 in this case)It serves as a replacement for the built-in expm
    function, particularly in environments where a custom implementation is required.

    Inputs:
      A - A square matrix of size n x n, for which the matrix exponential is
          to be computed.

    Outputs:
      E - The matrix exponential of A, computed using a Taylor series expansion.

    Example: Matrix exponential of A
      A = [0 1; -1 0];
      E = expm_taylor(A);

    Example: INS unit quaternion propagation:
      q_ins = expm_taylor( Tquat(w_ins) * h ) * q_ins; % Exact discretization
      q_ins = q_ins / sqrt(q_ins' * q_ins);            % Normalization

    Original author: Thor I. Fossen
    Date: 2024-08-28
    Revisions:
    """
    A = np.asarray(A, dtype=float)
    E = np.eye(A.shape[0])
    term = np.eye(A.shape[0])
    k = 1
    while np.linalg.norm(term, np.inf) > 1e-6:
        term = np.linalg.matrix_power(A, k) / math.factorial(k)
        E = E + term
        k += 1
    return E
