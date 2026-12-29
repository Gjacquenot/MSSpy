"""Fluid-memory models from added mass and damping, ported from ``FDI_TOOLBOX``.

A transfer function is a pair ``(num, den)`` of coefficients in descending
powers of s. Both have the same length, as MATLAB ``tf`` stores them.

The choices that the MATLAB functions ask for with mouse clicks and prompts
(frequency range, wild points, model order) are keyword arguments.

Reference: T. Perez and T. I. Fossen (2009), Modeling, Identification and
Control 30(1), pp. 1-15.
"""

from collections.abc import Mapping

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..hydro.identification import fit_siso_fresp

Array = NDArray[np.float64]

DEFAULTS = {"OrdMax": 20, "AinfFlag": 1, "Method": 2, "Iterations": 20}

R2_THRESHOLD = 0.99


def EditAB(
    A: ArrayLike,
    B: ArrayLike,
    W: ArrayLike,
    *,
    wmin: float | None = None,
    wmax: float | None = None,
    wild: ArrayLike = (),
) -> tuple[Array, Array, Array]:
    """Select a frequency range and remove wild points.

    ``wmin`` and ``wmax`` select the closest frequencies, by default the first
    and the last. For each frequency in ``wild``, the closest sample is removed.
    A zero frequency at the start of the range is dropped. Return
    ``(Amod, Bmod, Wmod)``.
    """
    A, B, W = (np.asarray(x, dtype=float).ravel() for x in (A, B, W))
    if not A.size == B.size == W.size:
        raise ValueError("A, B and W must have the same length")

    def closest(value: float) -> int:  # the last of equally close samples
        distance = np.abs(value - W)
        return int(np.flatnonzero(distance == distance.min())[-1])

    first = 0 if wmin is None else closest(wmin)
    last = W.size - 1 if wmax is None else closest(wmax)
    if W[first] == 0:
        first += 1
    A, B, W = (x[first : last + 1] for x in (A, B, W))

    for point in np.atleast_1d(np.asarray(wild, dtype=float)):
        inside = np.flatnonzero((W[:-1] < point) & (point < W[1:]))
        if inside.size:
            k = inside[0]
            k += 0 if abs(W[k] - point) < abs(point - W[k + 1]) else 1
            A, B, W = (np.delete(x, k) for x in (A, B, W))
    if W.size < 2:
        raise ValueError("fewer than two frequencies are left")
    return A, B, W


def _fit(
    W: Array, response: Array, ord_num: int, order: int, MethOpt: ArrayLike
) -> tuple[Array, Array]:
    method, iterations = MethOpt
    Num, Den, _, _ = fit_siso_fresp(
        W, response, np.ones(W.size), ord_num, order, method, iterations
    )
    return Num, Den


def ident_retardation_FD(
    W: ArrayLike, Kw: ArrayLike, order: int, MethOpt: ArrayLike = (2, 20)
) -> tuple[Array, Array]:
    """Identify the fluid-memory model K(s) of the given order from K(jw).

    A zero at s = 0 and relative degree 1 are imposed. ``MethOpt`` holds the
    method of :func:`~msspy.hydro.identification.fit_siso_fresp` and its
    number of iterations.
    """
    if order < 2:
        raise ValueError("order must be at least 2")
    W = np.asarray(W, dtype=float).ravel()
    Kw = np.asarray(Kw, dtype=complex).ravel()
    scale = np.max(np.abs(Kw))
    Num, Den = _fit(W, Kw / scale / (1j * W), order - 2, order, MethOpt)
    return np.concatenate(([0.0], scale * Num, [0.0])), Den


def ident_retardation_FDna(
    W: ArrayLike, Ajw: ArrayLike, order: int, MethOpt: ArrayLike = (2, 20)
) -> tuple[Array, Array]:
    """Identify the model of the complex added mass when Ainf is unknown.

    ``Ajw = A(w) + B(w) / (jw)``. The leading coefficient of the returned
    numerator is the estimate of the infinite-frequency added mass.
    """
    W = np.asarray(W, dtype=float).ravel()
    Ajw = np.asarray(Ajw, dtype=complex).ravel()
    scale = np.max(np.abs(Ajw))
    Num, Den = _fit(W, Ajw / scale, order, order, MethOpt)
    return scale * Num, Den


def _r_squared(data: Array, fit: Array) -> float:
    error = data - fit
    spread = data - data.mean()
    with np.errstate(divide="ignore", invalid="ignore"):
        return 1 - (error @ error) / (spread @ spread)


def FDIRadMod(
    W: ArrayLike,
    A: ArrayLike,
    Ainf: float,
    B: ArrayLike,
    FDIopt: Mapping | None = None,
    *,
    wmin: float | None = None,
    wmax: float | None = None,
    wild: ArrayLike = (),
    order: int | None = None,
) -> tuple[tuple[Array, Array], float]:
    """Identify a radiation model. Return ``(Krad, Ainf_hat)``.

    ``Krad = (num, den)`` is the fluid-memory transfer function. ``FDIopt`` may
    set ``OrdMax``, ``AinfFlag`` (is ``Ainf`` known?), ``Method`` and
    ``Iterations``. The order starts at 2 and grows until the fit of A or of B
    has R^2 >= 0.99. If neither does, the order ``OrdMax + 1`` is used, as in
    MATLAB. ``order`` sets the final order instead, like the MATLAB prompt.

    When ``AinfFlag`` is 0, ``Ainf`` is only used to judge the first fit and
    ``Ainf_hat`` is estimated.
    """
    opt = {**DEFAULTS, **(FDIopt or {})}
    MethOpt = (opt["Method"], opt["Iterations"])
    A, B, W = EditAB(A, B, W, wmin=wmin, wmax=wmax, wild=wild)
    known = opt["AinfFlag"] != 0
    data = B + 1j * W * (A - Ainf) if known else B / (1j * W) + A

    def identify(n: int) -> tuple[tuple, float]:
        if known:
            return ident_retardation_FD(W, data, n, MethOpt), Ainf
        num, den = ident_retardation_FDna(W, data, n, MethOpt)
        estimate = num[0]
        P = np.concatenate((num - den * estimate, [0.0]))
        return (np.concatenate(([0.0], P[2 : n + 2])), den), estimate

    def is_poor(Krad: tuple[Array, Array], added_mass: float) -> bool:
        response = np.polyval(Krad[0], 1j * W) / np.polyval(Krad[1], 1j * W)
        r2B = _r_squared(B, response.real)
        r2A = _r_squared(A, response.imag / W + added_mass)
        return bool(r2B < R2_THRESHOLD and r2A < R2_THRESHOLD)

    n = 2
    Krad, _ = identify(n)
    poor = is_poor(Krad, Ainf)
    while poor:
        n += 1
        if n > opt["OrdMax"]:
            break
        Krad, estimate = identify(n)
        poor = is_poor(Krad, estimate)

    Krad, Ainf_hat = identify(n if order is None else order)
    return Krad, float(Ainf_hat)
