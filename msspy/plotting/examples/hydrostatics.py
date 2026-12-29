"""Figures of the hydrostatics examples, as in ``mssExamples``."""

from collections.abc import Mapping
from pathlib import Path

from .._figures import AQUA, BLACK, BLUE, GREEN, RED, Figure, figures, panel


def plotExLoadCondition(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Plot the natural periods of ``exLoadCondition`` with the design values."""
    rows = (
        (
            (data["T_draft"], data["T_heave"], data["T"], data["T3"]),
            r"$T_{heave} = 2\pi\sqrt{2T/g}$",
            "T (m)",
            "$T_3$ (s)",
            "Heave period $T_3$ (s) as a function of T (m)",
        ),
        (
            (data["GMT"], data["T_roll"], data["GM_T"], data["T4"]),
            f"$k_{{roll}}$ = {data['kappa_roll']:3.2f}",
            "$GM_T$ (m)",
            "$T_4$ (s)",
            "Roll period $T_4$ (s) as a function of $GM_T$ (m)",
        ),
        (
            (data["GML"], data["T_pitch"], data["GM_L"], data["T5"]),
            f"$k_{{pitch}}$ = {data['kappa_pitch']:3.2f}",
            "$GM_L$ (m)",
            "$T_5$ (s)",
            "Pitch period $T_5$ (s) as a function of $GM_L$ (m)",
        ),
    )
    with figures(basename, display) as new:
        figure = new(100, "Natural periods", (9, 10))
        for row, (values, label, xlabel, ylabel, title) in enumerate(rows):
            x, period, design, design_period = values
            axes = panel(
                figure,
                3,
                1,
                row + 1,
                xlabel=xlabel,
                ylabel=ylabel,
                title=title,
            )
            axes.plot(x, period, color=BLUE, linewidth=2, label=label)
            axes.plot(
                design,
                design_period,
                "*",
                color=RED,
                markersize=8,
                label="Loading condition",
            )
            axes.plot([0, x.max()], [design_period] * 2, color=BLACK, linewidth=1)
            axes.legend(loc="best")
    return new.figures


def plotExPlotGM(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Plot the stability parameters of ``exPlotGM`` against the depth."""
    zn = data["zn"]
    with figures(basename, display) as new:
        figure = new(1, "Hydrostatic stability", (11, 7))
        axes = panel(
            figure,
            1,
            1,
            1,
            xlabel="NED depth $z^n$ (m), positive downwards",
            ylabel="(m)",
            title="Hydrostatic Stability Parameters as a Function of Submersion Depth",
        )
        for name, style, color, label in (
            ("BG", "s-", GREEN, "BG = $-(z_G - z_B)$"),
            ("GM_T", "o-", RED, "$GM_T = BM_T - BG$"),
            ("BM_T", "^-", BLUE, "$BM_T$"),
            ("zG", "d-", AQUA, "$z_G$ (positive downwards)"),
            ("zB", "x-", BLACK, "$z_B$ (positive downwards)"),
        ):
            axes.plot(zn, data[name], style, color=color, markersize=4, label=label)
        axes.legend(loc="best")
    return new.figures
