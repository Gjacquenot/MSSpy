"""Figures of the path examples, as in ``mssExamples``."""

from collections.abc import Mapping
from pathlib import Path

import numpy as np

from .._figures import BLACK, BLUE, GREEN, MAGENTA, RED, Figure, figures, legend, panel


def plotExHermiteWaypoints(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Plot the Hermite path of ``exHermiteWaypoints``, its tangent and curvature."""
    with figures(basename, display) as new:
        figure = new(1, "Hermite spline", (9, 8))
        axes = panel(
            figure,
            1,
            1,
            1,
            xlabel="East (m)",
            ylabel="North (m)",
            title="$C^1$ Hermite spline through waypoints (North-East)",
        )
        axes.plot(data["y_path"], data["x_path"], color=BLUE, label="Path")
        axes.plot(data["y_wp"], data["x_wp"], "o", color=RED, label="Waypoints")
        vehicle = data["yVeh"], data["xVeh"]
        axes.plot(*vehicle, "o-", color=BLACK, label="Vehicle trajectory")
        projected = data["yProj"], data["xProj"]
        axes.plot(*projected, "x", color=BLACK, label="Projected points")
        errors = zip(*vehicle, *projected, strict=True)
        for i, (y_veh, x_veh, y_proj, x_proj) in enumerate(errors):
            axes.plot(
                [y_veh, y_proj],
                [x_veh, x_proj],
                color=GREEN,
                linewidth=2,
                label="Cross-track error" if i == 0 else None,
            )
        axes.set_aspect("equal", adjustable="datalim")
        axes.legend(loc="best")

        figure = new(2, "Path tangent and curvature", (9, 7))
        axes = panel(
            figure,
            2,
            1,
            1,
            xlabel=r"$\varpi$",
            ylabel="deg",
            title=r"Path tangent $\pi_h(\varpi)$",
        )
        axes.plot(data["w_path"], np.rad2deg(data["pi_h"]))
        axes = panel(
            figure,
            2,
            1,
            2,
            xlabel=r"$\varpi$",
            ylabel=r"$\kappa$",
            title=r"Path curvature $\kappa(\varpi)$",
        )
        axes.plot(data["w_path"], data["kappa"])
    return new.figures


def plotExHybridPath(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Plot the hybrid path of ``exHybridPath`` and its derivatives."""
    path, WP = data["path"], data["WP"]
    pd, direction = data["pd_s"], data["pd_der_s"][0]
    with figures(basename, display) as new:
        figure = new(1, "Hybrid path", (9, 7))
        axes = panel(figure, 1, 1, 1, xlabel="x-position", ylabel="y-position")
        axes.plot(WP[:, 0], WP[:, 1], "*", color=RED, label="Waypoints")
        e = np.linspace(0, 1, 101)
        for i, (a, b) in enumerate(zip(path.a, path.b, strict=True)):
            label = "Path" if i == 0 else None
            axes.plot(np.polyval(a, e), np.polyval(b, e), color=BLUE, label=label)
        axes.plot(*pd, "s", color=MAGENTA, label="$p_d(s)$")
        axes.plot(
            [pd[0], pd[0] + direction[0]],
            [pd[1], pd[1] + direction[1]],
            color=MAGENTA,
            label="Tangent",
        )
        axes.legend(loc="best")
        for k, derivative in enumerate(data["pd_der"], 1):
            figure = new(1 + k, f"Path derivative {k}", (9, 5))
            axes = panel(figure, 1, 1, 1, xlabel="s")
            axes.plot(data["s"], derivative[:, 0], label=f"$x_d^{{s^{k}}}$")
            axes.plot(data["s"], derivative[:, 1], label=f"$y_d^{{s^{k}}}$")
            legend(axes)
    return new.figures


def plotExPathGen(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Plot the cubic path segments, the path and the speed of ``exPathGen``."""
    theta, x_wp, y_wp = data["th_path"], data["x_wp"], data["y_wp"]
    with figures(basename, display) as new:
        figure = new(1, "Path segments", (11, 10))
        for index, name, title in (
            (1, "x", r"$x_d(\theta)$"),
            (3, "Dxth", r"$x_d'(\theta)$"),
            (5, "DDxth", r"$x_d''(\theta)$"),
            (2, "y", r"$y_d(\theta)$"),
            (4, "Dyth", r"$y_d'(\theta)$"),
            (6, "DDyth", r"$y_d''(\theta)$"),
        ):
            axes = panel(figure, 3, 2, index, title=title)
            if index <= 2:
                axes.plot(np.arange(5), x_wp if name == "x" else y_wp, "o", color=RED)
            for segment in range(4):
                axes.plot(theta[segment], data[name][segment])
            if index >= 5:
                axes.set_xlabel(r"$\theta$")

        figure = new(2, "Path", (8, 8))
        axes = panel(figure, 1, 1, 1, xlabel=r"$y_d(\theta)$", ylabel=r"$x_d(\theta)$")
        axes.plot(y_wp, x_wp, "o", color=RED, label="Waypoints")
        for segment in range(4):
            axes.plot(data["y"][segment], data["x"][segment])
        axes.set_aspect("equal", adjustable="datalim")
        legend(axes)

        t = data["t"]
        figure = new(3, "Speed and path variable", (9, 7))
        for row, (name, reference, title) in enumerate(
            (
                ("U", data["Uref"], "Speed $U_d(t)$ as a function of time t"),
                ("th", 1, r"Path variable $\theta(t)$ as a function of time t"),
            )
        ):
            axes = panel(figure, 2, 1, row + 1, xlabel="Time (s)", title=title)
            axes.plot(t, np.full(t.size, reference), color=BLACK, linewidth=1)
            axes.plot(t, data[name], color=BLUE, linewidth=2)
    return new.figures


def plotExSpline(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Compare the pchip and spline interpolations of ``exSpline``."""
    varpi, varpi_wp = data["varpi"], data["varpi_wp"]
    x_wp, y_wp = data["x_wp"], data["y_wp"]
    rows = (
        ((varpi_wp, x_wp), (varpi, data["x_p"]), (varpi, data["x_s"])),
        ((varpi_wp, y_wp), (varpi, data["y_p"]), (varpi, data["y_s"])),
        ((y_wp, x_wp), (data["y_p"], data["x_p"]), (data["y_s"], data["x_s"])),
    )
    labels = (
        (r"Path parameter $\varpi$", r"$x_d(\varpi)$"),
        (r"Path parameter $\varpi$", r"$y_d(\varpi)$"),
        ("East ($y_d$)", "North ($x_d$)"),
    )
    with figures(basename, display) as new:
        figure = new(1, "Path interpolation", (9, 11))
        for row, (lines, (xlabel, ylabel)) in enumerate(zip(rows, labels, strict=True)):
            axes = panel(figure, 3, 1, row + 1, xlabel=xlabel, ylabel=ylabel)
            waypoints, pchip, spline = lines
            axes.plot(*waypoints, "o", color=RED, label="Waypoints")
            axes.plot(*pchip, color=BLUE, label="pchip")
            axes.plot(*spline, "--", color=BLACK, label="spline")
            legend(axes)
    return new.figures
