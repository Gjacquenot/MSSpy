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

    MATLAB documentation
    --------------------
    From ``FDI_TOOLBOX/EditAB.m``:

    Function to prepare the data for identification:
    Select frequency range and eliminate wildpoints.

    Use: [Amod,Bmod,Wmod] = EditAB(A,B,W)

    A - vector of frequency dependent added mass A(w)
    B - vector of frequency dependent potential damping B(w)
    W - Vector of frequencies at which A(w) and B(w) are computed

    Description:

    The function first prompts the user to select the range of frequencies to
    for identification. This is done by clicking with the mouse on a
    plot of the added mass and damping. The low-frequency data point should be clicked
    first,
    then the high-frequency point, and finally press return. The selected data is
    then re-plotted.

    After selecting the frequency range, the function allows the elimination
    of data wildpoints. This is done by clicking the points that are to be
    eliminated. Click on all the points to be eliminated and then press
    enter. This process can be re-initialised within the function in case
    a point is deleted accidentally.

    You can test this for elements A(6,6) and B(6,6) using the WAMIT tanker data:

    > load tanker;
    > EditAB(reshape(vessel.A(6,6,:),60,1),reshape(vessel.B(6,6,:),60,1),vessel.freqs)

    Original author: Tristan Perez
    Date:      2009-09-01
    Revisions: 2021-03-06, minor bug fixes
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

    MATLAB documentation
    --------------------
    From ``FDI_TOOLBOX/ident_retardation_FD.m``:

    Script for the identification of a parametric
    radiation convolution model. The non parametric
    data Kw(jw) is used to estimate the parameters of a parametric model
    K(s) = P(s)/Q(s), and the parameters of P(s) and Q(s) are estimated
    from a LS problem:

    Theta_opt = argmin Sum_i |Kw(jwi)-P(Theta,jwi)/Q(Theta,jwi)|^2

    Use: [Ks]=ident_retardation_FD(W,Kw,order,MethOpt,PlotOpt)

    Output:
    Ks - the identified transfer function object

    Inputs:
    W,Kw - are the vectors of frequencies and the complex
           frequency response Kw(jw) = (B(w)-Binf)+jw*[A(w)-Ainf].
    order -order of the parametric model to identify.
    MethOpt - [method,iter] method options for LS freq dom regression:
              1-quasilinear, 2-iterative quasilinear
              3 - nonlinear iterative. (see fit_siso_fresp.m)
    PlotOpt - Plotting options for the identified model freq response
              PlotOpt= [PlotFlag,LogScale,wsFactor,wminFactor,wmaxFactor]
              PlotFlag = 1-plot/0-no plot.
              LogScale = 1-logarithmic/0-linear.
              wsFactor = sampling freq as a factor of W(2)-W(1);
              wminFactor = min freq as a factor of W(1);
              wmaxFactor = max freq as a factor of W(N);

              Example: PlotOpt=[1,1,0.1,0.5,2], plots in logarithmic scale
              the sampling freq to compute the frequency response is
              ws=0.1*(W(2)-W(1)); wmin = 0.5*W(1), and wmax=2*W(N).

    Original author: Tristan Perez
    Created: 2007-8-6
    Revised:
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

    MATLAB documentation
    --------------------
    From ``FDI_TOOLBOX/ident_retardation_FDna.m``:

    Script for the identification of a parametric model
    of the A(jw) = B(w)/(jw) - A(w)

    Theta_opt = argmin Sum_i |A(jwi)-P(Theta,jwi)/Q(Theta,jwi)|^2

    Use: [As]=ident_retardation_FD(W,Ajw,order,MethOpt,PlotOpt)

    Output:
    Ks - the identified transfer function object

    Inputs:
    W,Ajw - are the vectors of frequencies and the complex
           frequency response A(jw) = B(w)/(jw) - A(w).
    order -order of the parametric model to identify.
    MethOpt - [method,iter] method options for LS freq dom regression:
              1-quasilinear, 2-iterative quasilinear
              3 - nonlinear iterative. (see fit_siso_fresp.m)
    PlotOpt - Plotting options for the identified model freq response
              PlotOpt= [PlotFlag,LogScale,wsFactor,wminFactor,wmaxFactor]
              PlotFlag = 1-plot/0-no plot.
              LogScale = 1-logarithmic/0-linear.
              wsFactor = sampling freq as a factor of W(2)-W(1);
              wminFactor = min freq as a factor of W(1);
              wmaxFactor = max freq as a factor of W(N);

              Example: PlotOpt=[1,1,0.1,0.5,2], plots in logarithmic scale
              the sampling freq to compute the frequency response is
              ws=0.1*(W(2)-W(1)); wmin = 0.5*W(1), and wmax=2*W(N).

    Original author: Tristan Perez
    Created: 2007-8-6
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

    MATLAB documentation
    --------------------
    From ``FDI_TOOLBOX/FDIRadMod.m``:

    Frequency-domain identification of radiation function models of marine
    structures. This function identifies a SISO transfer function
    corresponding to the coupling specified.

    Use: [Krad,Ainf_hat]=FDIRadMod(W,A,Ainf,B,FDIopt,Dof)

    W      - is the vector of frequencies at which A(w) and B(w) are computed.
    A      - is the vector of frequency dependent added mass coefficients A(w),
    Ainf   -  is the infinite frequency added mass coefficient,
    B      - is the vector of potential damping coefficients B(w),
    FDIopt - is a structure with the following fields,

       FDIopt.OrdMax   - Maximum order of transfer function to be considered.
                         Typical value 20.
       FDIopt.AinfFlag - if set to 1, the algorithm uses Ainf (3D hydrodynamic data),
                         if set to 0, the algorithm estimates Ainf (2D hydrodynamic
                         data);
       FDIopt.Method   - There are 3 parameter estimation methods (1,2,3). See help
                         of fit_siso_fresp. Recommended method 2
                         (best trade off between accuracy and speed)
       FDIopt.Iterations - Related to parameter estimation methods 2 and 3. See help of
                         fit_siso_fresp. Typical value 20.
       FDIopt.PlotFlag - If set to 1 the function displays the results.
       FDIopt.LogLin   - logarithmic or linear frequency scale for plotting.
       FDIopt.wsFactor - Sample faster than the Hydrodynamic code for plotting.
                         Typical value 0.1.
       FDIopt.wminFactor - The minimum frequency to be used in the plot is
                         FDIopt.wminFactor*Wmin, where Wmin is the minimum
                         frequency of the dataset used for identification.
                         Typical value 0.1.
       FDIopt.wmaxFactor - the maximum frequency to be used in the plot is
                         FDIopt.wmaxFactor*Wmax, where Wmax is the maximum
                         frequency of the dataset used for identification.
                         Typical value 5.

    Dof [i j] - vector with the coupling to be identified. i=1,2,..,6. j=1,2,...,6.

    Description:

    The function first prompts the user to select the range of frequencies to
    for identification. This is done by clicking with the mouse on a
    plot of the added mass and damping. The low-frequency data point should be clicked
    first,
    then the high-frequency point, and finally press return. The selected data is
    then re-plotted.

    After selecting the frequency range, the function allows the elimination
    of data wildpoints. This is done by clicking the points that are to be
    eliminated. Click on all the points to be eliminated and then press
    enter. This does not affect the original data, so if a point is deleted
    accidentally, the function can be recalled.

    After preparing the data, the function estimates a best order
    approximation based on a measure of fitting of added-mass and damping.
    This is based on the coefficient of determination R2 commonly used in
    statistics.

    The used has the final option of changing the order via a keyboard input,
    or simply to accept the automatically estimated order and exit the function.

    Created by Tristan Perez (trisan.perez@ntnu.no)
    Date 2009/9/1, Trondheim, Norway.
    Revisions:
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
