"""Figures of the control examples, as in ``mssExamples``."""

from collections.abc import Mapping
from pathlib import Path

import numpy as np

from .._figures import BLACK, BLUE, RED, Figure, figures, legend, panel

_TIME = "Time (s)"


def plotExFeedback(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Plot the state and input of ``exFeedback``."""
    t = data["time"]
    with figures(basename, display) as new:
        figure = new(1, "State feedback", (9, 7))
        axes = panel(figure, 2, 1, 1, xlabel=_TIME, title="$x$")
        axes.plot(t, data["x"], label="State")
        axes.plot(t, np.full(t.size, data["r"]), label="Reference")
        legend(axes)
        axes = panel(figure, 2, 1, 2, xlabel=_TIME, title="$u$")
        axes.plot(t, data["u"])
    return new.figures


def plotExIntWindup(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Compare the controllers of ``exIntWindup`` with and without anti-windup."""
    t = data["time"]
    with figures(basename, display) as new:
        figure = new(1, "Integral anti-windup", (9, 8))
        titles = ("State $x$", "Integral state $z$", "Control $u$")
        for row, (name, title) in enumerate(zip("xzu", titles, strict=True)):
            axes = panel(figure, 3, 1, row + 1, xlabel=_TIME, title=title)
            axes.plot(t, data[name + "1"], label="Without anti-windup")
            axes.plot(t, data[name + "2"], label="With anti-windup")
            legend(axes)
    return new.figures


def plotExLQFinHor(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Plot the finite-horizon LQ controller of ``exLQFinHor``."""
    t, h = data["time"], data["h"]
    with figures(basename, display) as new:
        figure = new(1, "Finite-horizon LQ control", (10, 11))
        axes = panel(
            figure, 4, 1, 1, xlabel=_TIME, title="Output response to input r(t)"
        )
        axes.plot(t, data["x"], label=("$x_1$", "$x_2$"))
        axes.plot(t, data["x_ref"], "-.", label=("$x_{r1}$", "$x_{r2}$"))
        legend(axes)
        axes = panel(figure, 4, 1, 2, xlabel=_TIME, ylabel="Control input")
        axes.plot(t, data["u"], label="$u$")
        legend(axes)
        axes = panel(figure, 4, 1, 3, xlabel=_TIME, title="Dynamic behavior of P(t)")
        axes.plot(t, data["p11"], color=BLACK, label="$p_{11}$")
        axes.plot(t, data["p12"], "-.", label="$p_{12}$")
        axes.plot(t, data["p22"], "--", color=BLACK, label="$p_{22}$")
        legend(axes)
        axes = panel(figure, 4, 1, 4, xlabel=_TIME, title="Dynamic behavior of h(t)")
        axes.plot(t, h[:, 0], "-.", label="$h_{11}$")
        axes.plot(t, h[:, 1], label="$h_{12}$")
        legend(axes)
    return new.figures


def plotExKT(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Plot the Nomoto model fitted by ``exKT`` and the residuals."""
    t, r, r_fit = data["time"], data["r"], data["r_fit"]
    delta = f"{np.rad2deg(data['delta_R']):g} deg"
    with figures(basename, display) as new:
        figure = new(1, "Nomoto model fit", (10, 7))
        axes = panel(
            figure,
            2,
            1,
            1,
            xlabel=_TIME,
            ylabel="r (deg/s)",
            title=rf"Least-squares fit of the Mariner for $\delta$ = {delta}",
        )
        axes.plot(t, np.rad2deg(r), color=BLACK, linewidth=2, label="Nonlinear model")
        label = "Estimated 1st-order Nomoto model"
        axes.plot(t, np.rad2deg(r_fit), color=RED, linewidth=2, label=label)
        axes.legend(loc="lower right")
        axes = panel(
            figure,
            2,
            1,
            2,
            xlabel=_TIME,
            ylabel="Residuals (deg/s)",
            title="Residuals",
        )
        axes.plot(t, np.rad2deg(r - r_fit), color=BLUE)
    return new.figures


def plotExQuadProg(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Plot the cubic path of ``exQuadProg``: x(t), y(t), the path and speed."""
    t, x, y = data["t"], data["x"], data["y"]
    with figures(basename, display) as new:
        figure = new(1, "Cubic path", (8, 11))
        for row, (values, name) in enumerate(((x, "x(t) (m)"), (y, "y(t) (m)"))):
            panel(figure, 4, 1, row + 1, xlabel=_TIME, ylabel=name).plot(t, values)
        axes = panel(figure, 4, 1, 3, xlabel="y (m)", ylabel="x (m)", title="Path")
        axes.plot(data["y_wp"], data["x_wp"], "o", color=RED, label="Waypoints")
        axes.plot(y, x, color=BLUE, label="Path")
        axes.set_aspect("equal", adjustable="datalim")
        legend(axes)
        axes = panel(figure, 4, 1, 4, xlabel=_TIME, ylabel="U(t) (m/s)")
        axes.plot(t, data["U"])
    return new.figures


def plotExRefMod(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Compare the reference models of ``exRefMod``."""
    t = data["time"]
    delta, v_max = data["delta"], data["v_max"]
    lines = (
        ("y1", "-", BLUE, "Linear damping"),
        ("y2", "--", BLACK, rf"Nonlinear damping ($\delta$ = {delta:.1f})"),
        ("y3", "-.", RED, f"Velocity saturation ($v_{{max}}$ = {v_max:.1f} m/s)"),
    )
    title = "Reference Model with Nonlinear Damping and Velocity Saturation"
    with figures(basename, display) as new:
        figure = new(1, "Reference models", (10, 8))
        for column, ylabel in enumerate(("Position (m)", "Velocity (m/s)")):
            axes = panel(figure, 2, 1, column + 1, xlabel=_TIME, ylabel=ylabel)
            for name, style, color, label in lines:
                axes.plot(t, data[name][:, column], style, color=color, label=label)
            if column == 0:
                axes.set_title(title)
            else:
                axes.axhline(v_max, color=BLACK, linewidth=1)
            axes.legend(loc="best")
    return new.figures


def _sliding_mode(figure: Figure, rows: int, data: Mapping) -> None:
    """Yaw angle, yaw rate and rudder angle with what is desired of them."""
    t, xd = data["time"], data["xd"]
    for row, (first, second, labels, title) in enumerate(
        (
            (data["psi"], xd[:, 0], ("Actual", "Desired"), "yaw angles (deg)"),
            (data["r"], xd[:, 1], ("Actual", "Desired"), "yaw rates (deg/s)"),
            (data["delta"], data["delta_c"], ("Actual", "Commanded"), None),
        )
    ):
        title = (
            f"Actual and desired {title}"
            if title
            else "Actual and commanded rudder angles (deg)"
        )
        axes = panel(figure, rows, 1, row + 1, xlabel=_TIME, title=title)
        axes.plot(t, np.rad2deg(first), label=labels[0])
        axes.plot(t, np.rad2deg(second), label=labels[1])
        legend(axes)


def plotExSMC(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Plot the sliding-mode controller of ``exSMC``."""
    with figures(basename, display) as new:
        _sliding_mode(new(1, "Sliding-mode control", (9, 8)), 3, data)
    return new.figures


def plotExSTA(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Plot the super-twisting controller of ``exSTA``."""
    t = data["time"]
    with figures(basename, display) as new:
        figure = new(1, "Super-twisting control", (9, 11))
        _sliding_mode(figure, 4, data)
        axes = panel(figure, 4, 1, 4, xlabel=_TIME, title="STW variables")
        axes.plot(t, data["alpha"], color=RED, label=r"$\alpha$")
        axes.plot(t, 1000 * data["beta"], ":", color=BLUE, label=r"1000 $\beta$")
        axes.plot(t, 100 * data["v"], "-.", color=BLACK, label="100 $v$")
        legend(axes)
    return new.figures
