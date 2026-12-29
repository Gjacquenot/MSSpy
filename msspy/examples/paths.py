"""Path-generation examples of ``mssExamples``."""

from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator

from ..gnc.guidance import Waypoints
from ..gnc.paths import getPathSignals, hermiteSpline, hybridPath, projectToPath
from ..library.plotting import (
    BLACK,
    BLUE,
    GREEN,
    MAGENTA,
    RED,
    Figure,
    figures,
    legend,
    panel,
)


def exHermiteWaypoints(plotStep: int = 500) -> dict:
    """Project a vehicle on a constant course onto a Hermite path.

    The vehicle position and its projection are returned every ``plotStep``
    steps, five times, with the path (``w_path``, ``x_path``, ``y_path``, its
    angle ``pi_h`` and curvature ``kappa``) and the waypoints ``x_wp``,
    ``y_wp``.

    MATLAB documentation
    --------------------
    From ``mssExamples/exHermiteWaypoints.m``:

    The script computes a C1 cubic Hermite spline path through planar
    waypoints given in North-East coordinates. The script also simulates a
    vehicle moving at constant speed and constant course, projects the
    vehicle position onto the sampled path, and visualizes the corresponding
    cross-track error.

    The script:
      1) Generates a cubic Hermite spline path through the waypoints.
      2) Computes the path tangent angle pi_h(varpi) and curvature kappa(varpi).
      3) Simulates a vehicle trajectory in the North-East plane.
      4) Projects the vehicle position locally onto the path.
      5) Plots the path, vehicle trajectory, projected points, and the
         orthogonal cross-track error lines.

    Inputs:
      The script uses internally defined:
        wpt.pos.x  - Waypoint North coordinates (m)
        wpt.pos.y  - Waypoint East coordinates (m)
        Umax       - Maximum/path-following speed used in the spline setup (m/s)
        h          - Sampling time for vehicle simulation (s)

    Outputs:
      Figure 1:
        - Hermite spline path
        - Waypoints
        - Simulated vehicle trajectory
        - Projected points on the path
        - Cross-track error lines

      Figure 2:
        - Path tangent angle pi_h(varpi)
        - Path curvature kappa(varpi)

    Original author: Thor I. Fossen
    Date:      2026-03-30
    """
    Umax, h = 1.0, 0.1
    wpt = Waypoints(x=[0, 150, 300, 400, 200], y=[0, 120, -50, 200, 300])
    path = hermiteSpline(wpt, Umax, h)

    dsFwd, k_old = 2000, 0
    xN, yE, chi = 0.0, 100.0, np.deg2rad(20)
    Nsim = 5
    xVeh, yVeh = np.zeros(Nsim), np.zeros(Nsim)
    xProj, yProj = np.zeros(Nsim), np.zeros(Nsim)
    for i in range(Nsim):
        for _ in range(plotStep):
            xN += h * Umax * np.cos(chi)
            yE += h * Umax * np.sin(chi)
            proj = projectToPath(
                path.w_path, path.x_path, path.y_path, xN, yE, path.pi_h, k_old, dsFwd
            )
            k_old = proj.k
        xVeh[i], yVeh[i] = xN, yE
        xProj[i], yProj[i] = proj.xp, proj.yp
    return {
        "x_path": path.x_path,
        "y_path": path.y_path,
        "xVeh": xVeh,
        "yVeh": yVeh,
        "xProj": xProj,
        "yProj": yProj,
        "w_path": path.w_path,
        "pi_h": path.pi_h,
        "kappa": path.kappa,
        "x_wp": np.array(wpt.x),
        "y_wp": np.array(wpt.y),
    }


def exHybridPath(s: float = 1.0, lambda_: float = 0.25, r: int = 2) -> dict:
    """Hybrid path through nine waypoints and its signals.

    ``pd_s`` and ``pd_der_s`` are the signals at ``s``; ``pd`` and ``pd_der``
    sample the whole path every 0.01. ``WP`` holds the waypoints.

    MATLAB documentation
    --------------------
    From ``mssExamples/exHybridPath.m``:

    The function calculates a hybrid continuous path based on specified
    waypoints. Use the example file 'ExHybridPath.m' to generate and test
    the hybrid path.

    Dependencies:
      getPathSignal.m - Generates the coefficients for subpaths between
                        given waypoints

    Original author: Roger Skjetne
    Date created:  2014-02-10  Roger Skjetne.
    Revised:
      2024-06-12 : Added compatibility to GNU Octave.
    """
    X_wp = [0, 5, 10, 15, 20, 25, 30, 35, 40]
    Y_wp = [0, 9, 10, 11, 20, 10, 20, 10, 20]
    path = hybridPath(np.column_stack((X_wp, Y_wp)), r, lambda_)
    pd_s, pd_der_s = getPathSignals(path, s)

    grid = 0.01 * np.arange(100 * path.NumSubpaths + 1)
    signals = [getPathSignals(path, value) for value in grid]
    return {
        "path": path,
        "WP": np.column_stack((X_wp, Y_wp)),
        "pd_s": pd_s,
        "pd_der_s": pd_der_s,
        "s": grid,
        "pd": np.array([pd for pd, _ in signals]),
        "pd_der": [np.array([der[k] for _, der in signals]) for k in range(path.Order)],
    }


def _pva(th: float, kind: str) -> np.ndarray:
    """Row of the position, velocity or acceleration of a cubic at ``th``."""
    rows = {
        "p": [th**3, th**2, th, 1],
        "v": [3 * th**2, 2 * th, 1, 0],
        "a": [6 * th, 2, 0, 0],
    }
    return np.array(rows[kind], dtype=float)


def _cubic_path(waypoints: Sequence[float], start: float, final: float) -> np.ndarray:
    """Coefficients of four cubics with continuous velocity and acceleration."""
    x1, x2, x3, x4, x5 = waypoints
    y = [start, x1, x2, x2, 0, 0, x3, x3, 0, 0, x4, x4, 0, 0, x5, final]
    A = np.zeros((16, 16))
    A[0, :4] = _pva(0, "v")
    A[1, :4] = _pva(0, "p")
    row = 2
    for knot in (1, 2, 3):
        left, right = slice(4 * knot - 4, 4 * knot), slice(4 * knot, 4 * knot + 4)
        A[row, left] = _pva(knot, "p")
        A[row + 1, right] = _pva(knot, "p")
        for offset, kind in ((2, "v"), (3, "a")):
            A[row + offset, left] = -_pva(knot, kind)
            A[row + offset, right] = _pva(knot, kind)
        row += 4
    A[14, 12:] = _pva(4, "p")
    A[15, 12:] = _pva(4, "v")
    return np.linalg.solve(A, np.array(y, dtype=float)).reshape(4, 4)


def exPathGen() -> dict:
    """Cubic path through five waypoints and a speed profile along segment 1.

    ``th``, ``x``, ``y`` and their derivatives have one row per segment. The
    waypoints are ``x_wp``, ``y_wp`` and the speed command is ``Uref``.

    MATLAB documentation
    --------------------
    From ``mssExamples/exPathGen.m``:

    Path generation using cubic polynomials.

    Cubic spline between two points
      x(th)     =   a3*th^3 + a2*th^2 + a1*th + a0
      dx/dt(th) = 3*a3*th^2 + 2*a2*th + a1

    Original author: Thor I. Fossen
    Date:       1 November 2002
    Revisions:
      13 February 2012  - Replaced Ylabel with label
       7 March 2021     - Moved function pva.m to the end of the file
    """
    x_wp, y_wp = [0, 200, 400, 700, 1000], [0, 200, 500, 400, 1200]
    Acoeff = _cubic_path(x_wp, 10, 190)
    Bcoeff = _cubic_path(y_wp, 0, 0)

    th_path = np.array([np.linspace(i, i + 1, 101) for i in range(4)])
    out = {"Acoeff": Acoeff, "Bcoeff": Bcoeff, "th_path": th_path}
    for name, coefficients in (("x", Acoeff), ("y", Bcoeff)):
        for order, key in enumerate((name, f"D{name}th", f"DD{name}th")):
            out[key] = np.array(
                [
                    np.polyval(np.polyder(c, order) if order else c, th)
                    for c, th in zip(coefficients, th_path, strict=True)
                ]
            )

    T, Uref, h = 10.0, 5.0, 0.1
    U, th = 0.0, 0.0
    profile = []
    while th < 1:
        xth = np.polyval(np.polyder(Acoeff[0]), th)
        yth = np.polyval(np.polyder(Bcoeff[0]), th)
        th += h * (U / np.sqrt(xth**2 + yth**2))
        U += h * (-U + Uref) / T
        profile.append((len(profile) * h, U, th))
    out["t"], out["U"], out["th"] = np.array(profile).T
    out.update(x_wp=np.array(x_wp), y_wp=np.array(y_wp), Uref=Uref)
    return out


def exSpline() -> dict:
    """Cubic Hermite (pchip) and spline interpolation of waypoints.

    MATLAB documentation
    --------------------
    From ``mssExamples/exSpline.m``:

    Cubic Hermite and spline interpolation of waypoints.

    Original author: Thor I. Fossen
    Date:      2002-07-06
    Revisions:
    """
    varpi_wp = np.array([0, 40, 60, 80, 100])
    x_wp = np.array([0, 100, 500, 700, 1000])
    y_wp = np.array([0, 100, 100, 200, 160])
    varpi = np.arange(101.0)
    return {
        "varpi": varpi,
        "x_p": PchipInterpolator(varpi_wp, x_wp)(varpi),
        "y_p": PchipInterpolator(varpi_wp, y_wp)(varpi),
        "x_s": CubicSpline(varpi_wp, x_wp)(varpi),
        "y_s": CubicSpline(varpi_wp, y_wp)(varpi),
        "varpi_wp": varpi_wp,
        "x_wp": x_wp,
        "y_wp": y_wp,
    }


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
