"""Numerical methods ported from MSS ``LIBRARY/numericalMethods``."""

import math
from collections.abc import Callable
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

Array = NDArray[np.float64]


def euler2(xdot: ArrayLike, x: ArrayLike, h: float) -> Array:
    """Return the next state by forward Euler integration."""
    return np.asarray(x, dtype=float) + h * np.asarray(xdot, dtype=float)


def rk4(Function: Callable[..., Any], h: float, x: ArrayLike, *args: Any) -> Array:
    """Return the next state of x_dot = Function(x, *args) using Runge-Kutta 4."""
    x = np.asarray(x, dtype=float)
    k1 = np.asarray(Function(x, *args))
    k2 = np.asarray(Function(x + 0.5 * h * k1, *args))
    k3 = np.asarray(Function(x + 0.5 * h * k2, *args))
    k4 = np.asarray(Function(x + h * k3, *args))
    return x + (h / 6) * (k1 + 2 * k2 + 2 * k3 + k4)


def invQR(A: ArrayLike) -> Array:
    """Return the inverse of ``A`` from its QR factorization."""
    A = np.asarray(A, dtype=float)
    if np.linalg.matrix_rank(A) < A.shape[0]:
        raise ValueError("The matrix is near-singular and not invertible")
    Q, R = np.linalg.qr(A)
    return np.linalg.solve(R, Q.T)


def expm_squaresPade(A: ArrayLike) -> Array:
    """Return the matrix exponential by scaling and squaring a (6, 6) Pade form."""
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
    """Return the matrix exponential by a truncated Taylor series."""
    A = np.asarray(A, dtype=float)
    E = np.eye(A.shape[0])
    term = np.eye(A.shape[0])
    k = 1
    while np.linalg.norm(term, np.inf) > 1e-6:
        term = np.linalg.matrix_power(A, k) / math.factorial(k)
        E = E + term
        k += 1
    return E
