"""Frequency and impulse response tools, ported from MSS ``HYDRO/utils``."""

from collections.abc import Mapping

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.linalg import eigh, hankel, solve, solve_continuous_lyapunov, svd, svdvals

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

    MATLAB documentation
    --------------------
    From ``HYDRO/utils/invfreqs.m``:

    INVFREQS Analog filter least squares fit to frequency response data.
      [B,A] = INVFREQS(H,W,nb,na) gives real numerator and denominator
      coefficients B and A of orders nb and na respectively, where
      H is the desired complex frequency response of the system at frequency
      points W, and W contains the frequency values in radians/s.
      INVFREQS yields a filter with real coefficients.  This means that it is
      sufficient to specify positive frequencies only; the filter fits the data
      conj(H) at -W, ensuring the proper frequency domain symmetry for a real
      filter.

      [B,A]=INVFREQS(H,W,nb,na,Wt) allows the fit-errors to the weighted
      versus frequency.  LENGTH(Wt)=LENGTH(W)=LENGTH(H).
      Determined by minimization of sum |B-H*A|^2*Wt over the freqs in W.

      [B,A] = INVFREQS(H,W,nb,na,Wt,ITER) does another type of fit:
      Sum |B/A-H|^2*Wt is minimized with respect to the coefficients in B and
      A by numerical search in at most ITER iterations.  The A-polynomial is
      then constrained to be stable.  [B,A]=INVFREQS(H,W,nb,na,Wt,ITER,TOL)
      stops the iterations when the norm of the gradient is less than TOL.
      The default value of TOL is 0.01.  The default value of Wt is all ones.
      This default value is also obtained by Wt=[].

      [B,A]=INVFREQS(H,W,nb,na,Wt,ITER,TOL,'trace') provides a textual
      progress report of the iteration.

      [B,A] = INVFREQS(H,W,'complex',NB,NA,...) creates a complex filter.  In
      this case, no symmetry is enforced.

      See also FREQZ, FREQS, INVFREQZ.

      Original author(s): J.O. Smith and J.N. Little, 4-23-86
                 J.N. Little, 4-27-88, revised
                 Lennart Ljung, 9-21-92, rewritten
                 T. Krauss, 10-22-92, trace mode made optional
      Copyright 1988-2004 The MathWorks, Inc.
      $Revision: 1.7.4.2 $  $Date: 2004/12/26 22:16:07 $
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

    MATLAB documentation
    --------------------
    From ``HYDRO/utils/fit_siso_fresp.m``:

    Function to fit a continuous SISO TF to
    a frequency response data based on invfreqs.m

    The non parametric
    data H(jw) is used to estimate the parameters of a parametric model
    H(s) = P(s)/Q(s), and the parameters of P(s) and Q(s) are estimated
    from a LS problem:

    Theta_opt = argmin Sum_i |Kw(jwi)-P(Theta,jwi)/Q(Theta,jwi)|^2

    Use:
    [Num,Den,Fresp_hat]=fit_siso_fresp(Omega,Fresp,Weight,ord_num,ord_den,method,iter)

    inputs:
    Omega -  vector of freqs rad/sec
    Fresp -  complex freq response of the system to approximate
    Weight-  vector of weightings for LS
    ord_num- order of numerator
    ord_den- order of denominator
    iter   - number of iterations
    method - =1 Levy (quasi linearization) Theta_opt = argmin Sum_i |Q(Theta,jwi)
    Kw(jwi)-P(Theta,jwi)|^2
             =2 iterative Levy with Den from previous iterations as previous weight
             =3 NL LS based on Gauss-Newton

    The method 2 is faster than 3 and gives the same results.
    s
    Original author: Tristan Perez
    Date:   2007.8.4
    _________________________________________________________________________

    MSS HYDRO is a Matlab toolbox for guidance, navigation and control.
    The toolbox is part of the Marine Systems Simulator (MSS).

    From ``FDI_TOOLBOX/fit_siso_fresp.m``:

    Function to fit a continuous SISO TF to
    a frequency response data.

    The functions is based on invfreqs.m of Matlab Signal Processing
    Toolbox.

    The non parametric
    data H(jw) is used to estimate the parameters of a parametric model
    H(s) = P(s)/Q(s), and the parameters of P(s) and Q(s) are estimated
    from a LS problem:

    Theta_opt = argmin Sum_i |Kw(jwi)-P(Theta,jwi)/Q(Theta,jwi)|^2

    Use:
    [Num,Den,Fresp_hat]=fit_siso_fresp(Omega,Fresp,Weight,ord_num,ord_den,method,iter)

    inputs:
    Omega -  vector of freqs rad/sec
    Fresp -  complex freq response of the system to approximate
    Weight-  vector of weightings for LS
    ord_num- order of numerator
    ord_den- order of denominator
    iter   - number of iterations
    method - =1 Levy (quasi linearization) Theta_opt = argmin Sum_i |Q(Theta,jwi)
    Kw(jwi)-P(Theta,jwi)|^2
            =2 iterative Levy with Den from previous iterations as previous weight
            =3 NL LS based on Gauss-Newton

    The method 2 is faster than 3 and gives the same results.

    Original author: Tristan Perez
    Date:   2007.8.4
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
