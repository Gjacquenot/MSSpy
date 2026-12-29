"""Frequency and impulse response tools, ported from MSS ``HYDRO/utils``."""

from collections.abc import Mapping

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.linalg import hankel, svdvals

Array = NDArray[np.float64]


def _stabilize(a: Array) -> Array:
    """Reflect the roots of ``a`` in the right half plane."""
    v = np.roots(a)
    v = np.where(v.real > 0, -v, v)
    return np.atleast_1d(np.poly(v)).real


def invfreqs(
    g: ArrayLike,
    w: ArrayLike,
    nb: int,
    na: int,
    wt: ArrayLike | None = None,
    maxiter: int | None = None,
    tol: float = 0.01,
) -> tuple[Array, Array]:
    """Fit ``b(s)/a(s)`` of orders ``nb`` and ``na`` to the response ``g(j w)``.

    Without ``maxiter`` the equation error is minimized by linear least
    squares. With it, a damped Gauss-Newton search minimizes the output error
    and keeps the denominator stable. Return ``(b, a)`` with a[0] = 1.
    """
    g = np.asarray(g, dtype=complex).ravel()
    w = np.asarray(w, dtype=float).ravel()
    wf = np.ones(w.size) if wt is None else np.ravel(wt).astype(float)
    if g.size != w.size or wf.size != w.size:
        raise ValueError("g, w and wt must have the same length")
    wf = np.sqrt(wf)
    OM = (1j * w) ** np.arange(max(na, nb) + 1)[:, None]
    OMb = OM[nb::-1].T  # descending powers
    OMa = OM[na::-1].T
    OMd = OM[na - 1 :: -1].T if na else OM[:0].T

    D = np.hstack((OMd * g[:, None], -OMb)) * wf[:, None]
    R = (D.conj().T @ D).real
    Vd = (D.conj().T @ (-g * OM[na] * wf)).real
    th = np.linalg.solve(R, Vd)
    a, b = np.concatenate(([1.0], th[:na])), th[na:]
    if maxiter is None:
        return b, a

    def response(b: Array, a: Array) -> NDArray[np.complex128]:
        return (OMb @ b) / (OMa @ a)

    def cost(GC: NDArray[np.complex128]) -> float:
        e = (GC - g) * wf
        return np.vdot(e, e).real

    a = _stabilize(a)
    GC = response(b, a)
    Vcap = cost(GC)
    t = np.concatenate((a[1:], b))
    gndir = 2 * tol + 1
    iteration, stuck = 0, False
    while np.linalg.norm(gndir) > tol and iteration < maxiter and not stuck:
        iteration += 1
        denominator = (OMa @ a)[:, None]
        D3 = np.hstack((OMd * (-GC[:, None] / denominator), OMb / denominator))
        D3 = D3 * wf[:, None]
        R = (D3.conj().T @ D3).real
        Vd = (D3.conj().T @ ((GC - g) * wf)).real
        gndir = np.linalg.solve(R, Vd)

        step, trials, V1 = 1.0, 0, Vcap + 1
        while Vcap < V1 and trials < 20:
            t1 = t - step * gndir
            if trials == 19:
                t1 = t.copy()
            a, b = np.concatenate(([1.0], t1[:na])), t1[na:]
            a = _stabilize(a)
            t1[:na] = a[1:]
            GC = response(b, a)
            V1 = cost(GC)
            step /= 2
            trials += 1
            if trials == 10:  # try a gradient direction instead
                gndir = Vd / np.linalg.norm(R, 2) * len(R)
                step = 1.0
            if trials == 20:
                stuck = True
        t, Vcap = t1, V1
    return b, a


def fit_siso_fresp(
    Omega: ArrayLike,
    Fresp: ArrayLike,
    Weight: ArrayLike,
    ord_num: int,
    ord_den: int,
    method: int,
    iter: int = 30,
) -> tuple[Array, Array, Array, bool]:
    """Fit a transfer function. Return ``(Num, Den, Fresp_hat, stable)``.

    ``method`` is 1 (linear least squares), 2 (iteratively reweighted least
    squares) or 3 (Gauss-Newton output error).
    """
    Omega = np.asarray(Omega, dtype=float).ravel()
    if method == 1:
        Num, Den = invfreqs(Fresp, Omega, ord_num, ord_den, Weight)
    elif method == 2:
        Weight = np.ones(Omega.size)
        for _ in range(iter):
            Num, Den = invfreqs(Fresp, Omega, ord_num, ord_den, Weight)
            Weight = 1 / np.abs(np.polyval(Den, 1j * Omega)) ** 2
    elif method == 3:
        Num, Den = invfreqs(Fresp, Omega, ord_num, ord_den, Weight, iter)
    else:
        raise ValueError("method must be 1, 2 or 3")
    Fresp_hat = np.polyval(Num, 1j * Omega) / np.polyval(Den, 1j * Omega)
    stable = bool(np.all(np.roots(Den).real < 0))
    return Num, Den, Fresp_hat, stable


def imp2svd(Y: ArrayLike) -> Array:
    """Singular values of the Hankel matrix of an impulse response."""
    Y = np.asarray(Y, dtype=float).ravel()
    return svdvals(hankel(Y[1:]))


def retardation(
    t: ArrayLike, w: ArrayLike, B: ArrayLike, i: int = 0, j: int = 0
) -> Array:
    """Retardation function from the damping at equally spaced frequencies.

    ``B`` is a vector, or a (6, 6, n) array of which the element ``i, j``
    (0-based) is used.
    """
    t = np.asarray(t, dtype=float).ravel()
    w = np.asarray(w, dtype=float).ravel()
    B = np.asarray(B, dtype=float)
    if B.ndim == 3:
        B = B[i, j]
    B = B.ravel()
    weights = np.full(w.size, 1.0)
    weights[[0, -1]] = 0.5  # trapezoidal rule
    values = B * np.cos(np.outer(t, w))
    values[:, 0] = B[0]
    return 2 / np.pi * (w[1] - w[0]) * values @ weights


def ABCtransform(vessel: Mapping, striptheory: str) -> tuple[Array, Array]:
    """Return ``(A, B)``; for "veres" data, surge is estimated from sway.

    Strip theory gives no surge added mass or damping, which are set to those
    of sway scaled to the zero-frequency surge added mass of a slender body.
    """
    A = np.array(vessel["A"], dtype=float)
    B = np.array(vessel["B"], dtype=float)
    if striptheory == "veres":
        main = vessel["main"]
        A11_0 = 2.7 * (main["rho"] / main["Lpp"] ** 2) * main["nabla"] ** (5 / 3)
        alpha = A11_0 / A[1, 1].flat[0]
        A[0, 0] = alpha * A[1, 1]
        B[0, 0] = alpha * B[1, 1]
    return A, B
