"""Plots of the INS and attitude estimation simulations, from MSS ``INS/SIM*.m``.

Red is the truth or the measurements, the other colours are estimates.
"""

from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from ..library.kinematics import q2euler
from ._figures import BLACK, BLUE, GREEN, RED, Axes, Figure, figures, legend, panel

Array = NDArray[np.float64]

_AXES = (BLUE, GREEN, BLACK)


def _estimates(
    axes: Axes,
    t: Array,
    truth: Array,
    estimate: Array,
    names: Sequence[str],
    truth_name: str,
) -> None:
    """Three true signals in red, three estimates, and their legend."""
    true_lines = axes.plot(t, truth, color=RED, linewidth=1)
    lines = [
        axes.plot(t, estimate[:, i], color=color)[0] for i, color in enumerate(_AXES)
    ]
    legend(axes, [*lines, true_lines[0]], [*names, truth_name])


def _position(
    axes: Axes,
    t: Array,
    t_m: Array,
    y_m: Array,
    estimate: Array,
    f_fast: float,
    f_slow: float,
) -> None:
    """Position measurements as crosses and the three position estimates."""
    measured = axes.plot(t_m, y_m, "x", color=RED)
    lines = [
        axes.plot(t, estimate[:, i], color=color)[0] for i, color in enumerate(_AXES)
    ]
    names = [f"Estimate {n} at {f_fast:g} Hz" for n in ("$x_N$", "$y_E$", "$z_D$")]
    legend(
        axes,
        [*lines, measured[0]],
        [*names, f"Position measurements at {f_slow:g} Hz"],
    )


def _labels(
    symbols: Iterable[str], f_fast: float, prefix: str = "Estimate"
) -> list[str]:
    return [f"{prefix} {symbol} at {f_fast:g} Hz" for symbol in symbols]


_EULER = (r"$\phi$", r"$\theta$", r"$\psi$")


def _attitude_estimation(
    data: Mapping, basename: str | Path | None, display: bool, method: str
) -> dict[int, Figure]:
    t, deg = data["t"], np.rad2deg
    euler = np.array([q2euler(quat) for quat in data["quat_est"]])
    with figures(basename, display) as new:
        figure = new(1, f"{method}: Euler angles", (9, 9))
        for i, (name, symbol) in enumerate(
            zip(("Roll", "Pitch", "Yaw"), _EULER, strict=True)
        ):
            axes = panel(
                figure,
                3,
                1,
                i + 1,
                xlabel="Time (s)",
                title=f"{name} angle [deg]",
            )
            axes.plot(t, deg(data["euler"][:, i]), label=symbol)
            axes.plot(t, deg(euler[:, i]), label=f"{symbol} (estimate)")
            legend(axes)
        figure = new(2, f"{method}: ARS bias", (9, 9))
        for i, (name, axis) in enumerate(
            zip(("roll", "pitch", "yaw"), "xyz", strict=True)
        ):
            symbol = f"$b_{{{axis},ars}}$"
            axes = panel(
                figure, 3, 1, i + 1, xlabel="Time (s)", title=f"ARS {name} bias"
            )
            axes.plot(t, data["b_ars"][:, i], label=symbol)
            axes.plot(t, data["b_ars_est"][:, i], label=f"{symbol} (estimate)")
            legend(axes)
    return new.figures


def plotSIMquatMEKF(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Plot the Euler angles and gyro biases of ``SIMquatMEKF``."""
    return _attitude_estimation(data, basename, display, "MEKF")


def plotSIMquatObserver(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Plot the Euler angles and gyro biases of ``SIMquatObserver``."""
    return _attitude_estimation(data, basename, display, "Nonlinear observer")


def plotSIMaidedINSheave(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Plot the depth, velocity and bias estimates of ``SIMaidedINSheave``."""
    t, x, x_hat = data["t"], data["x"], data["x_hat"]
    f_s, f_pos = data["f_s"], data["f_pos"]
    with figures(basename, display) as new:
        figure = new(1, "Heave estimation", (9, 9))
        axes = panel(figure, 3, 1, 1, xlabel="Time (s)", title="Down position [m]")
        axes.plot(
            data["t_m"],
            data["y_m"],
            "x",
            color=RED,
            label=f"Measurement at {f_pos:g} Hz",
        )
        axes.plot(t, x_hat[:, 0], color=BLUE, label=f"Estimate at {f_s:g} Hz")
        axes.invert_yaxis()  # Down is positive
        legend(axes)
        for i, title, truth in (
            (1, "Down velocity [m/s]", "True down velocity"),
            (2, "Acc bias", "True acc bias"),
        ):
            axes = panel(figure, 3, 1, i + 1, xlabel="Time (s)", title=title)
            axes.plot(t, x[:, i], color=RED, label=f"{truth} at {f_s:g} Hz")
            axes.plot(t, x_hat[:, i], color=BLUE, label=f"Estimate at {f_s:g} Hz")
            if i == 1:  # the Down velocity
                axes.invert_yaxis()
            legend(axes)
    return new.figures


def plotSIMaidedINSeuler(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Plot the navigation states, attitude and gyro bias of the aided INS."""
    t, x, x_hat = data["t"], data["x"], data["x_hat"]
    f_fast, f_slow = data["f_fast"], data["f_slow"]
    position, deg = data["position"], np.rad2deg
    compass = data["attitudeMethod"] == "compass"
    with figures(basename, display) as new:
        figure = new(1, "Translational states", (10, 11))
        axes = panel(figure, 3, 1, 1, xlabel="Time [s]", title="Position [m]")
        _position(axes, t, position[:, 0], position[:, 1:4], x_hat, f_fast, f_slow)
        axes = panel(figure, 3, 1, 2, xlabel="Time [s]", title="Velocity [m/s]")
        _estimates(
            axes,
            t,
            x[:, 3:6],
            x_hat[:, 3:6],
            _labels(("$v_N$", "$v_E$", "$v_D$"), f_fast),
            f"True velocity at {f_fast:g} Hz",
        )
        axes = panel(
            figure,
            3,
            1,
            3,
            xlabel="Time [s]",
            title=r"Accelerometer bias [m/s$^2$]",
        )
        _estimates(
            axes,
            t,
            x[:, 6:9],
            x_hat[:, 6:9],
            _labels((f"$b_{{{a},acc}}$" for a in "xyz"), f_fast),
            f"True accelerometer bias at {f_fast:g} Hz",
        )

        figure = new(2, "Attitude", (10, 8 if compass else 5))
        rows = 2 if compass else 1
        axes = panel(
            figure,
            rows,
            1,
            1,
            xlabel="Time [s]",
            title="Euler angles [deg]" if compass else "AHRS Euler angles [deg]",
        )
        _estimates(
            axes,
            t,
            deg(x[:, 9:12]),
            deg(data["theta_hat"]),
            _labels(_EULER, f_fast, "Estimate" if compass else "AHRS"),
            f"True Euler angles at {f_fast:g} Hz",
        )
        if compass:
            axes = panel(
                figure,
                2,
                1,
                2,
                xlabel="Time [s]",
                title="Angular-rate bias [deg/s]",
            )
            _estimates(
                axes,
                t,
                deg(x[:, 12:15]),
                deg(data["b_ars_hat"]),
                _labels((f"$b_{{{a},ars}}$" for a in "xyz"), f_fast),
                f"True ARS bias at {f_fast:g} Hz",
            )
    return new.figures


def plotSIMaidedINSquat(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Plot the states estimated by the quaternion-based aided INS."""
    t, x, x_ins = data["t"], data["x"], data["x_ins"]
    f_fast, f_slow = data["f_fast"], data["f_slow"]
    position, deg = data["position"], np.rad2deg
    Theta = np.array([q2euler(quat) for quat in x_ins[:, 9:13]])
    with figures(basename, display) as new:
        figure = new(1, "Translational states", (10, 11))
        axes = panel(figure, 3, 1, 1, xlabel="Time [s]", title="Position [m]")
        _position(axes, t, position[:, 0], position[:, 1:4], x_ins, f_fast, f_slow)
        for row, columns, symbols, truth, title in (
            (
                2,
                slice(3, 6),
                ("$v_N$", "$v_E$", "$v_D$"),
                "True velocity",
                "Velocity [m/s]",
            ),
            (
                3,
                slice(6, 9),
                [f"$b_{{{a},acc}}$" for a in "xyz"],
                "True acceleration bias",
                r"Acceleration bias [m/s$^2$]",
            ),
        ):
            axes = panel(figure, 3, 1, row, xlabel="Time [s]", title=title)
            _estimates(
                axes,
                t,
                x[:, columns],
                x_ins[:, columns],
                _labels(symbols, f_fast),
                f"{truth} at {f_fast:g} Hz",
            )

        figure = new(2, "Attitude", (10, 8))
        axes = panel(figure, 2, 1, 1, xlabel="Time [s]", title="Euler angles [deg]")
        _estimates(
            axes,
            t,
            deg(x[:, 9:12]),
            deg(Theta),
            _labels(_EULER, f_fast),
            f"True Euler angles at {f_fast:g} Hz",
        )
        axes = panel(
            figure, 2, 1, 2, xlabel="Time [s]", title="Angular rate bias [deg/s]"
        )
        _estimates(
            axes,
            t,
            deg(x[:, 12:15]),
            deg(x_ins[:, 13:16]),
            _labels((f"$b_{{{a},ars}}$" for a in "xyz"), f_fast),
            f"True ARS bias at {f_fast:g} Hz",
        )
    return new.figures
