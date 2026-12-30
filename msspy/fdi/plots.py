"""Figures of the FDI toolbox: the data kept by ``EditAB`` and the identified models.

MATLAB draws them inside ``EditAB``, ``ident_retardation_FD``,
``ident_retardation_FDna`` and ``FDIRadMod``; here each has its plot function.
"""

from collections.abc import Mapping
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..library.plotting import BLUE, GRAY, RED, Figure, figures, legend, panel
from .radiation import DEFAULTS, EditAB, ident_retardation_FDna

Array = NDArray[np.float64]

# How MATLAB samples the models that it draws
PLOT_DEFAULTS = {"wsFactor": 0.1, "wminFactor": 0.1, "wmaxFactor": 5}

_DATA = {"color": RED, "marker": "o", "markersize": 4}
_MODEL = {"color": BLUE, "linestyle": "--", "linewidth": 2}
_FREQUENCY = "Frequency [rad/s]"


def _frequencies(W: Array, opt: Mapping) -> Array:
    """MATLAB's ``wminFactor*W(1):wsFactor*(W(2)-W(1)):wmaxFactor*W(end)``."""
    step = opt["wsFactor"] * (W[1] - W[0])
    first, last = opt["wminFactor"] * W[0], opt["wmaxFactor"] * W[-1]
    return first + step * np.arange(int(np.floor((last - first) / step + 1e-9)) + 1)


def _response(model: tuple, w: Array) -> Array:
    """The frequency response of a transfer function ``(num, den)``."""
    num, den = model
    return np.polyval(num, 1j * w) / np.polyval(den, 1j * w)


def plotEditAB(
    A: ArrayLike,
    B: ArrayLike,
    W: ArrayLike,
    *,
    wmin: float | None = None,
    wmax: float | None = None,
    wild: ArrayLike = (),
    basename: str | Path | None = None,
    display: bool = True,
) -> dict[int, Figure]:
    """Plot added mass and damping, with the data that ``EditAB`` keeps (figure 101).

    The points that the range and the wild points leave out are grey.
    """
    Amod, Bmod, Wmod = EditAB(A, B, W, wmin=wmin, wmax=wmax, wild=wild)
    W = np.asarray(W, dtype=float).ravel()
    with figures(basename, display) as new:
        figure = new(101, "Data for identification", (8, 7))
        for row, values, kept, name in (
            (1, A, Amod, "A(w)"),
            (2, B, Bmod, "B(w)"),
        ):
            axes = panel(figure, 2, 1, row, xlabel=_FREQUENCY, ylabel=name)
            if Wmod.size < W.size:
                values = np.asarray(values, dtype=float).ravel()
                axes.plot(W, values, "o", color=GRAY, markersize=4, label="Left out")
            axes.plot(Wmod, kept, **_DATA, label="Used")
            if Wmod.size < W.size:
                legend(axes)
    return new.figures


def _identification(
    W: ArrayLike,
    response: ArrayLike,
    model: tuple,
    symbol: str,
    LogScale: bool,
    opt: Mapping,
    basename: str | Path | None,
    display: bool,
) -> dict[int, Figure]:
    """Magnitude and phase of the data and of the model fitted to it."""
    W = np.asarray(W, dtype=float).ravel()
    response = np.asarray(response, dtype=complex).ravel()
    w = _frequencies(W, opt)
    found = _response(model, w)
    order = len(model[1]) - 1

    def magnitude(values: Array) -> Array:
        return 20 * np.log10(np.abs(values)) if LogScale else np.abs(values)

    with figures(basename, display) as new:
        figure = new(1, "Frequency response identification", (8, 7))
        for row, curve, name in (
            (1, magnitude, f"|{symbol}(jw)|" + (" [dB]" if LogScale else "")),
            (
                2,
                lambda values: np.angle(values, deg=True),
                f"Ang({symbol}(jw)) [deg]",
            ),
        ):
            axes = panel(figure, 2, 1, row, xlabel="W [rad/s]", ylabel=name)
            axes.plot(W, curve(response), "o", color=RED, markersize=4, label="Data")
            axes.plot(w, curve(found), color=BLUE, label=f"Estimate, order = {order}")
            if LogScale:
                axes.set_xscale("log")
            legend(axes)
        figure.axes[0].set_title("Frequency response identification")
    return new.figures


def plotIdent_retardation_FD(
    W: ArrayLike,
    Kw: ArrayLike,
    Ks: tuple,
    *,
    LogScale: bool = True,
    wsFactor: float = 0.1,
    wminFactor: float = 0.1,
    wmaxFactor: float = 5,
    basename: str | Path | None = None,
    display: bool = True,
) -> dict[int, Figure]:
    """Plot ``Kw`` and the model ``Ks`` of ``ident_retardation_FD`` (figure 1).

    The keyword arguments are the ``PlotOpt`` of MATLAB.
    """
    opt = {"wsFactor": wsFactor, "wminFactor": wminFactor, "wmaxFactor": wmaxFactor}
    return _identification(W, Kw, Ks, "H", LogScale, opt, basename, display)


def plotIdent_retardation_FDna(
    W: ArrayLike,
    Ajw: ArrayLike,
    As: tuple,
    *,
    LogScale: bool = True,
    wsFactor: float = 0.1,
    wminFactor: float = 0.1,
    wmaxFactor: float = 5,
    basename: str | Path | None = None,
    display: bool = True,
) -> dict[int, Figure]:
    """Plot ``Ajw`` and the model ``As`` of ``ident_retardation_FDna`` (figure 1).

    The keyword arguments are the ``PlotOpt`` of MATLAB.
    """
    opt = {"wsFactor": wsFactor, "wminFactor": wminFactor, "wmaxFactor": wmaxFactor}
    return _identification(W, Ajw, As, "A", LogScale, opt, basename, display)


def plotFDIRadMod(
    W: ArrayLike,
    A: ArrayLike,
    B: ArrayLike,
    Krad: tuple,
    Ainf_hat: float,
    FDIopt: Mapping | None = None,
    Dof: tuple = (1, 1),
    *,
    wmin: float | None = None,
    wmax: float | None = None,
    wild: ArrayLike = (),
    basename: str | Path | None = None,
    display: bool = True,
) -> dict[int, Figure]:
    """Plot the radiation model of ``FDIRadMod`` against the data.

    ``W``, ``A``, ``B``, ``FDIopt``, ``wmin``, ``wmax`` and ``wild`` are those
    given to ``FDIRadMod``, and ``Krad`` and ``Ainf_hat`` what it returned.
    ``Dof`` only names the coupling in the titles. With ``AinfFlag`` set,
    figure 102 holds the fluid-memory model, the added mass and the damping.
    Without it, figure 102 is the fluid-memory model alone and figure 103
    compares ``A(w) + B(w)/(jw)``, the added mass and the damping.
    ``FDIopt`` may also set ``wsFactor``, ``wminFactor`` and ``wmaxFactor``.
    """
    opt = {**DEFAULTS, **PLOT_DEFAULTS, **(FDIopt or {})}
    A, B, W = EditAB(A, B, W, wmin=wmin, wmax=wmax, wild=wild)
    w = _frequencies(W, opt)
    K = _response(Krad, w)
    order = len(Krad[1]) - 1
    dof = f"DoF {Dof[0]}{Dof[1]}"
    A_model = K.imag / w + Ainf_hat
    B_model = K.real
    model = f"Estimate, order {order}"
    known = opt["AinfFlag"] != 0

    def decibels(values: Array) -> Array:
        return 20 * np.log10(np.abs(values))

    def degrees(values: Array) -> Array:
        return np.angle(values, deg=True)

    def draw(
        figure: Figure,
        place: tuple,
        data: Array | None,
        curve: Array,
        title: str,
        name: str,
        limits: tuple,
    ) -> None:
        axes = panel(figure, *place, title=title, xlabel=_FREQUENCY, ylabel=name)
        if data is not None:
            axes.plot(W, data, **_DATA, label="Data")
        axes.plot(w, curve, **_MODEL, label=model)
        axes.set_xscale("log")
        axes.set_xlim(*limits)

    with figures(basename, display) as new:
        if known:
            Kw = B + 1j * W * (A - Ainf_hat)
            limits = (0.01, 10)
            figure = new(102, "Radiation model", (11, 8))
            for place, data, curve, title, name in (
                (
                    (2, 2, 1),
                    decibels(Kw),
                    decibels(K),
                    f"Convolution model {dof}",
                    "|K(jw)| [dB]",
                ),
                ((2, 2, 3), degrees(Kw), degrees(K), "", "Phase K(jw) [deg]"),
                ((2, 2, 2), A, A_model, f"Added mass {dof}", "Added mass"),
                ((2, 2, 4), B, B_model, f"Potential damping {dof}", "Damping"),
            ):
                draw(figure, place, data, curve, title, name, limits)
            figure.axes[2].axhline(Ainf_hat, color=GRAY, label="Ainf")
        else:
            limits = (w[0], w[-1])
            figure = new(102, "Fluid-memory model", (8, 7))
            title = f"Fluid-memory model frequency response {dof}"
            draw(figure, (2, 1, 1), None, decibels(K), title, "|K(jw)| [dB]", limits)
            draw(
                figure,
                (2, 1, 2),
                None,
                degrees(K),
                "",
                "Phase K(jw) [deg]",
                limits,
            )

            # the model of A(w) + B(w)/(jw) that FDIRadMod fitted
            Ac = B / (1j * W) + A
            method = (opt["Method"], opt["Iterations"])
            As = _response(ident_retardation_FDna(W, Ac, order, method), w)
            figure = new(103, "Added mass and damping", (11, 8))
            for place, data, curve, title, name in (
                ((2, 2, 1), np.abs(Ac), np.abs(As), dof, "|Ac(jw)|"),
                ((2, 2, 3), degrees(Ac), degrees(As), "", "Phase Ac(jw) [deg]"),
                ((2, 2, 2), A, A_model, dof, "Added mass"),
                ((2, 2, 4), B, B_model, "", "Damping"),
            ):
                draw(figure, place, data, curve, title, name, limits)
        for figure in new.figures.values():
            for axes in figure.axes:
                axes.legend()  # where it hides the least data
    return new.figures
