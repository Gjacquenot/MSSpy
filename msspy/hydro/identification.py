"""Frequency and impulse response tools of MSS ``HYDRO/utils`` and ``FDI_TOOLBOX``."""

from collections.abc import Mapping

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.linalg import (
    eigh,
    hankel,
    lstsq,
    solve,
    solve_continuous_lyapunov,
    svd,
    svdvals,
)

Array = NDArray[np.float64]


def _real_ls(A: NDArray[np.complex128], y: NDArray[np.complex128], w: Array) -> Array:
    """The real ``x`` minimizing ``sum(w**2 * abs(A x - y)**2)``."""
    A, y = w[:, None] * A, w * y
    return lstsq(np.vstack((A.real, A.imag)), np.concatenate((y.real, y.imag)))[0]


def _stable_den(a: Array) -> tuple[Array, bool]:
    """Mirror unstable poles, and move those on the imaginary axis just left.

    Return the denominator and whether all its roots are in the left half plane.
    """
    p = np.roots(a)
    # Recheck after reconstruction: clustered poles are sensitive to the
    # rounding of high-order polynomial coefficients
    ok = bool(np.all(p.real < 0))
    for _ in range(8):
        if ok:
            break
        p = -np.maximum(np.abs(p.real), np.sqrt(np.finfo(float).eps)) + 1j * p.imag
        a = np.atleast_1d(np.poly(p).real)
        p = np.roots(a)
        ok = bool(np.all(p.real < 0))
    return a, ok


def fit_siso_fresp(
    Omega: ArrayLike,
    Fresp: ArrayLike,
    Weight: ArrayLike | None,
    ord_num: int,
    ord_den: int,
    method: int,
    iter: int = 30,
) -> tuple[Array, Array, NDArray[np.complex128], bool]:
    """Fit a transfer function. Return ``(Num, Den, Fresp_hat, stable)``.

    ``Weight`` holds one nonnegative weight per frequency, or is ``None`` for
    unit weights. ``method`` is 1 (linear least squares), 2 (iteratively
    reweighted least squares) or 3 (Gauss-Newton output error). ``iter`` is the
    number of fits of method 2, or the most updates of method 3.

    MATLAB documentation
    --------------------
    From ``FDI_TOOLBOX/fit_siso_fresp.m``:

    FIT_SISO_FRESP Fit a real continuous-time transfer function P(s)/Q(s).
    Omega is a vector of frequencies (rad/s) and Fresp contains H(j*Omega).
    Weight contains nonnegative least-squares weights, or [] for unit weights.
    ord_num and ord_den specify the orders of P and Q. Q is monic.

    Method 1: Levy equation error, minimizing sum(Weight .* abs(P-H.*Q).^2).
    Method 2: Iterative Levy, reweighting by 1/abs(Q_previous)^2.
              As in the original routine, the first fit uses unit weights.
    Method 3: Gauss-Newton output error with stable poles and backtracking.
    iter is the number of fits for method 2 or maximum updates for method 3.

    Num and Den are row vectors in descending powers of s. Fresp_hat has
    the shape of Omega. stable is true if all poles have negative real parts.

    Original function by Tristan Perez, 2007-08-04.
    2026-12-31: Implemented the three fits using MATLAB/Octave matrix operations.
    """
    s = 1j * np.asarray(Omega, dtype=float).ravel()
    H = np.asarray(Fresp, dtype=complex).ravel()
    if s.size != H.size or not s.size:
        raise ValueError("Omega and Fresp must have the same nonzero length")
    if method not in (1, 2, 3):
        raise ValueError("method must be 1, 2 or 3")
    Weight = np.asarray([] if Weight is None else Weight)
    if not Weight.size or method == 2:
        Weight = np.ones(s.size)
    if (
        Weight.size != s.size
        or np.iscomplexobj(Weight)
        or not np.all(np.isfinite(Weight) & (Weight >= 0))
        or not np.any(Weight)
    ):
        raise ValueError(
            "Weight must hold one nonnegative finite value per frequency, not all zero"
        )
    w = np.sqrt(Weight.ravel().astype(float))

    # Each row is P(s) - H(s) Q(s), with the leading term of Q moved to the
    # right-hand side
    P = s[:, None] ** np.arange(ord_num, -1, -1)
    Q = s[:, None] ** np.arange(ord_den - 1, -1, -1)
    A = np.hstack((P, -H[:, None] * Q))
    y = H * s**ord_den
    n = ord_num + 1

    def split(x: Array) -> tuple[Array, Array]:
        return x[:n], np.concatenate(([1.0], x[n:]))

    Num, Den = split(_real_ls(A, y, w))
    if method == 2:
        for _ in range(1, iter):
            scale = np.abs(np.polyval(Den, s))
            Num, Den = split(
                _real_ls(A, y, 1 / np.maximum(scale, np.spacing(scale.max())))
            )
    elif method == 3:
        Den, ok = _stable_den(Den)
        if not ok:
            raise ValueError("no stable initial fit: try a lower model order")
        D = np.polyval(Den, s)
        Num = _real_ls(P / D[:, None], H, w)
        for _ in range(iter):
            T = np.polyval(Num, s) / D
            residual = H - T
            cost = np.linalg.norm(w * residual)
            # derivatives of P/Q with respect to numerator and denominator
            J = np.hstack((P, -T[:, None] * Q)) / D[:, None]
            step = _real_ls(J, residual, w)
            trial = np.inf
            for alpha in 2.0 ** -np.arange(13):
                b = Num + alpha * step[:n]
                a, ok = _stable_den(Den + np.concatenate(([0], alpha * step[n:])))
                if not ok:
                    trial = np.inf
                    continue
                d = np.polyval(a, s)
                trial = np.linalg.norm(w * (H - np.polyval(b, s) / d))
                if trial < cost:
                    Num, Den, D = b, a, d
                    break
            if not trial < cost or cost - trial <= 1e-10 * cost:
                break

    Fresp_hat = (np.polyval(Num, s) / np.polyval(Den, s)).reshape(np.shape(Omega))
    stable = bool(np.all(np.roots(Den).real < 0))
    return Num, Den, Fresp_hat, stable


def imp2svd(Y: ArrayLike) -> Array:
    """Singular values of the Hankel matrix of an impulse response.

    MATLAB documentation
    --------------------
    From ``HYDRO/utils/imp2svd.m``:

    Y - is vector containing the samples of the impulse
          response of a SISO system.

    Original author: Tristan Perez
    Date:   2007.8.4
    _________________________________________________________________________

    MSS HYDRO is a Matlab toolbox for guidance, navigation and control.
    The toolbox is part of the Marine Systems Simulator (MSS).
    """
    Y = np.asarray(Y, dtype=float).ravel()
    return svdvals(hankel(Y[1:]))


def retardation(
    t: ArrayLike, w: ArrayLike, B: ArrayLike, i: int = 0, j: int = 0
) -> Array:
    """Retardation function from the damping at equally spaced frequencies.

    ``B`` is a vector, or a (6, 6, n) array of which the element ``i, j``
    (0-based) is used.

    MATLAB documentation
    --------------------
    From ``HYDRO/utils/retardation.m``:

    Kij = retardation(t,w,B,i,j) computes the retardation function:

      Kij(t) = int_0^t Bij(w)*cos(w*tau)*dtau

    using the trapezoidal rule (w must be equally spaced). For SISO systems
    use K = retardation(t,w,B)

    Thor I. Fossen
    2005-05-29
    _________________________________________________________________________

    MSS HYDRO is a Matlab toolbox for guidance, navigation and control.
    The toolbox is part of the Marine Systems Simulator (MSS).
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


def _imp2ss(y: Array, tol: float) -> tuple[Array, Array, Array, float]:
    """Discrete-time realization of the impulse response ``y``, after Kung.

    ``y[0]`` is the direct term. The order is the smallest for which twice the
    sum of the Hankel singular values that are left out is at most ``tol`` times
    the largest one.
    """
    H = hankel(y[1:])
    U, values, Vt = svd(H)
    left_out = 2 * np.cumsum(values[::-1])[::-1]
    n = int(np.sum(left_out > tol * values[0]))
    U, root, Vt = U[:, :n], np.sqrt(values[:n]), Vt[:n]
    shifted = np.vstack((H[1:], np.zeros(H.shape[1])))
    A = (U.T @ shifted @ Vt.T) / np.outer(root, root)
    return A, root * Vt[:, 0], U[0] * root, float(y[0])


def _square_root(P: Array) -> Array:
    """``L`` with ``L @ L.T == P``, for a positive semidefinite ``P``."""
    values, vectors = eigh((P + P.T) / 2)
    return vectors * np.sqrt(np.clip(values, 0, None))


def _balanced_truncation(
    A: Array, B: Array, C: Array, order: int
) -> tuple[Array, Array, Array]:
    """Square-root balanced truncation of a stable continuous-time SISO model."""
    Lp = _square_root(solve_continuous_lyapunov(A, -np.outer(B, B)))
    Lq = _square_root(solve_continuous_lyapunov(A.T, -np.outer(C, C)))
    U, values, Vt = svd(Lq.T @ Lp)
    # states that the input cannot reach or the output cannot see are dropped
    r = min(order, int(np.sum(values > values[0] * values.size * 1e-14)))
    left = (Lq @ U[:, :r]).T / np.sqrt(values[:r])[:, None]
    right = (Lp @ Vt[:r].T) / np.sqrt(values[:r])
    return left @ A @ right, left @ B, C @ right


def retardation2ss(
    K: ArrayLike, dT: float, order: int
) -> tuple[Array, Array, Array, Array]:
    """State-space model ``(A, B, C, D)`` of a retardation function.

    ``K`` holds its samples every ``dT`` seconds, from time 0, until it has
    died out. The model has ``order`` states, or fewer if the samples do not
    carry that many. ``D`` is not zero: it is close to ``dT * K[0] / 2``.

    MATLAB does this with ``imp2ss`` and ``balmr`` of the Robust Control
    Toolbox. The same two steps are written here from the published methods:
    the realization of Kung from the Hankel matrix, with the default tolerance
    of ``imp2ss`` (0.01 of the largest singular value) on the bound
    2 * (sum of the singular values left out), the inverse Tustin transform,
    then square-root balanced truncation. The transfer function is that of
    MATLAB; the states may differ. It was compared with ``imp2ss`` and ``balmr``
    of an old release of the toolbox (1988-2004), run in GNU Octave: see
    ``tests/toolbox``. The error of the model falls with ``dT``.

    MATLAB documentation
    --------------------
    From ``HYDRO/utils/retardation2ss.m``:

    RETARDATION2SS (MSS Hydro)

    Sys = retardation2ss(K,Ts,order,PlotFlag) estimates a state-space realization
    from a single DOF retardation function via realization theory.
    The functions uses the Kung's SVD algorithm implemented in
    imp2ss.m of the robust control toolbox followed by order reduction
    via Square-root balanced truncation balmr.m

    Inputs:
     K     - Samples of the retardation function
     dT    - Sampling period [s]
     order - Order of the LTI system approximation.

    Output:
     [A,B,C,D] - State-space model

     Original author: Tristan Perez
     Date:      2007-08-13
     Revisions: 2007-08-24 modified to match Hydro syntax
    _________________________________________________________________________

    MSS HYDRO is a Matlab toolbox for guidance, navigation and control.
    The toolbox is part of the Marine Systems Simulator (MSS).
    """
    K = np.asarray(K, dtype=float).ravel()
    if K.size < 2 or not np.any(K[1:]):
        raise ValueError("K must hold samples that are not all zero")
    if not dT > 0:
        raise ValueError("dT must be positive")
    if order < 1:
        raise ValueError("order must be at least 1")
    scale = K.max()
    if scale == 0:  # MATLAB divides by it
        scale = np.abs(K).max()

    # MATLAB calls imp2ss(K, dT, 1, 1): dT is the sampling time and the two ones
    # are the numbers of inputs and outputs. The tolerance is not passed, so it
    # is the default of imp2ss, 0.01 of the largest singular value.
    Ad, Bd, Cd, Dd = _imp2ss(K / scale, 0.01)
    # inverse Tustin transform
    identity = np.eye(Ad.shape[0])
    inverse = solve(identity + Ad, identity)
    A = 2 / dT * (Ad - identity) @ inverse
    B = 2 / np.sqrt(dT) * inverse @ Bd
    C = 2 / np.sqrt(dT) * Cd @ inverse
    D = Dd - Cd @ inverse @ Bd

    A, B, C = _balanced_truncation(A, B, C, order)
    return A, B[:, None], dT * scale * C[None, :], np.array([[dT * scale * D]])


def ABCtransform(vessel: Mapping, striptheory: str) -> tuple[Array, Array]:
    """Return ``(A, B)``; for "veres" data, surge is estimated from sway.

    Strip theory gives no surge added mass or damping, which are set to those
    of sway scaled to the zero-frequency surge added mass of a slender body.

    MATLAB documentation
    --------------------
    From ``HYDRO/utils/ABCtransform.m``:

    [Anew,Bnew] = ABCtransform(vessel,striptheory,plot_flag)

    inputs:  vessel                               MSS vessel structure
             striptheory = {'veres'}              software program
             plot_flag                            1 = plots raw data in MSS axes
                                                  0 or empty = no plotting

    outputs: Anew                                 new A terms
             Bnew                                 new B terms

    Original author: Thor I. Fossen
    Date:      2007-08-24
    Revisions: 2009-09-10 new estimate for A11
               2021-03-07 new estimates for A11 and B11
               2026-09-28 removed legacy viscous damping computation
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
