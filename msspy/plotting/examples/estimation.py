"""Figures of the estimation examples, as in ``mssExamples``."""

from collections.abc import Mapping
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from .._figures import (
    BLACK,
    BLUE,
    GREEN,
    RED,
    Figure,
    Figures,
    figures,
    legend,
    panel,
)

Array = NDArray[np.float64]

_TIME = "Time (s)"
_SILVER = "#b3b3b3"  # MATLAB's [0.7 0.7 0.7]


def plotExEKF(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Plot the output of ``exEKF``: position and velocity with their estimates.

    With ``basename``, figure ``n`` is saved at 300 dpi as
    ``<basename>_fig<n>.png``. ``display`` shows the figures. Return the
    figures by their MATLAB figure number. The other plot functions of this
    package take the same arguments and return the same.
    """
    t, x, x_hat = data["time"], data["x"], data["x_hat"]
    t_m, y_m = data["t_m"], data["y_m"]
    f_s, f_gnss = (f"{1 / np.median(np.diff(v)):g}" for v in (t, t_m))
    with figures(basename, display) as new:
        figure = new(1, "Extended Kalman filter", (9, 7))
        axes = panel(figure, 2, 1, 1, xlabel=_TIME, title="Position $x_1$")
        axes.plot(t_m, y_m, "x", color=BLUE, label=f"Measurement at {f_gnss} Hz")
        axes.plot(t, x_hat[:, 0], color=RED, label=f"Estimate at {f_s} Hz")
        axes.legend(loc="upper left")
        axes = panel(figure, 2, 1, 2, xlabel=_TIME, title="Velocity $x_2$")
        axes.plot(t, x[:, 1], color=BLUE, label=f"True velocity at {f_s} Hz")
        axes.plot(t, x_hat[:, 1], color=RED, label=f"Estimate at {f_s} Hz")
        legend(axes)
    return new.figures


def plotExEKFparameterEstimation(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Plot the states and the estimated parameter of the EKF."""
    t, x, x_hat, a = data["time"], data["x"], data["x_hat"], data["a"]
    with figures(basename, display) as new:
        figure = new(1, "EKF parameter estimation", (9, 8))
        for row, (args, labels, title) in enumerate(
            (
                (
                    (t, data["y_m"], x_hat[:, 0]),
                    ("Measurement $y = x_1$", r"Estimate $\hat{x}_1$"),
                    "Position $x_1$",
                ),
                (
                    (t, x[:, 1], x_hat[:, 1]),
                    ("True velocity $x_2$", r"Estimate $\hat{x}_2$"),
                    "Velocity $x_2$",
                ),
                (
                    (t[[0, -1]], [a, a], x_hat[:, 2]),
                    ("True parameter $a$", r"Estimate $\hat{x}_3$"),
                    "Parameter $a$",
                ),
            )
        ):
            time, true, estimate = args
            axes = panel(figure, 3, 1, row + 1, xlabel=_TIME, title=title)
            axes.plot(time, true, color=BLUE, label=labels[0])
            axes.plot(t, estimate, color=RED, label=labels[1])
            legend(axes)
    return new.figures


def plotExKF(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Plot the yaw angle and yaw rate of ``exKF`` with their estimates."""
    t, x, x_hat = data["time"], data["x"], data["x_hat"]
    t_m, y_m = data["t_m"], data["y_m"]
    f_s, f_m = (f"{1 / np.median(np.diff(v)):g}" for v in (t, t_m))
    with figures(basename, display) as new:
        figure = new(1, "Kalman filter", (9, 7))
        axes = panel(figure, 2, 1, 1, xlabel=_TIME, title="Yaw angle $x_1$")
        axes.plot(t_m, y_m, "x", color=BLUE, label=f"Measurement at {f_m} Hz")
        axes.plot(t, x_hat[:, 0], color=RED, label=f"Estimate at {f_s} Hz")
        axes.legend(loc="upper left")
        axes = panel(figure, 2, 1, 2, xlabel=_TIME, title="Yaw rate $x_2$")
        axes.plot(t, x[:, 1], color=BLUE, label=f"True yaw rate at {f_s} Hz")
        axes.plot(t, x_hat[:, 1], color=RED, label=f"Estimate at {f_s} Hz")
        legend(axes)
    return new.figures


def plotExINSwaveFilter(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Compare the notch filters of ``exINSwaveFilter``, with and without LP."""
    t = data["time"]
    with figures(basename, display) as new:
        figure = new(1, "INS wave filtering", (11, 8))
        for row, (suffix, title) in enumerate(
            (("", "Notch Filters"), ("_LP", "Notch + LP Filters"))
        ):
            axes = panel(
                figure,
                2,
                1,
                row + 1,
                xlabel=_TIME,
                ylabel="Amplitude",
                title=f"Comparison of {title} for INS Wave Filtering",
            )
            axes.plot(t, data["u"], color=GREEN, label="LF+WF test signal")
            axes.plot(t, data["u_LF"], color=BLACK, label="Sawtooth LF signal")
            axes.plot(t, data["y_RK4" + suffix], color=BLUE, label="RK4 filter")
            axes.plot(t, data["y_IIR" + suffix], color=RED, label="IIR filter")
            legend(axes)
    return new.figures


def plotExWaveFreqObserver(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Plot the estimated wave encounter frequency of ``exWaveFreqObserver``."""
    t = data["time"]
    with figures(basename, display) as new:
        figure = new(1, "Wave frequency observer", (10, 7))
        axes = panel(
            figure,
            2,
            1,
            1,
            xlabel=_TIME,
            ylabel="rad/s",
            title="Wave Frequency Estimation using Nonlinear Observer",
        )
        axes.axhline(data["omega_0"], color=BLACK, linewidth=2, label="True frequency")
        axes.plot(t, data["omega_e"], color=BLUE, label="Estimated frequency")
        legend(axes)
        axes = panel(figure, 2, 1, 2, xlabel=_TIME, title="Position measurement")
        axes.plot(t, data["u"], color=GREEN, label="LF+WF test signal")
        axes.plot(t, data["u_LF"], color=BLACK, label="Sawtooth LF signal")
        legend(axes)
    return new.figures


def _heading_filter(new: Figures, data: Mapping, title: str, bias_label: str) -> dict:
    """Figures 1 and 2 of the two autopilots with wave filtering."""
    t = data["time"]
    names = ("psi", "r", "delta", "delta_c", "psi_w", "y")
    names = (*names, "psi_w_hat", "psi_hat", "r_hat", "b_hat")
    deg = {name: np.rad2deg(data[name]) for name in names}
    figure = new(1, "Heading and wave filtering", (10, 9))
    axes = panel(figure, 3, 1, 1, ylabel="Heading (deg)", title=title)
    axes.plot(t, deg["y"], color=_SILVER, label="Compass (LF + WF)")
    axes.plot(t, deg["psi"], color=BLUE, label="True LF heading")
    axes.plot(t, deg["psi_hat"], color=RED, label="Estimated LF heading")
    setpoint = np.full(t.size, np.rad2deg(data["psi_ref"]))
    axes.plot(t, setpoint, "--", color=BLACK, label="Setpoint")
    axes.legend(loc="lower right")
    axes = panel(figure, 3, 1, 2, ylabel="WF heading (deg)")
    axes.plot(t, deg["psi_w"], color=BLUE, label="True")
    axes.plot(t, deg["psi_w_hat"], color=RED, label="Estimated")
    axes.set_xlim(max(0, t[-1] - 100), t[-1])  # the last 100 s of wave motion
    legend(axes)
    axes = panel(figure, 3, 1, 3, xlabel=_TIME, ylabel="Yaw rate (deg/s)")
    axes.plot(t, deg["r"], color=BLUE, label="True LF rate")
    axes.plot(t, deg["r_hat"], color=RED, label="Estimated LF rate")
    legend(axes)

    figure = new(2, "Rudder and bias", (10, 7))
    axes = panel(
        figure,
        2,
        1,
        1,
        ylabel="Rudder (deg)",
        title="Rudder response and estimated bias",
    )
    axes.plot(t, deg["delta_c"], "--", color=RED, label="Command")
    axes.plot(t, deg["delta"], color=BLUE, label="Actual")
    legend(axes)
    axes = panel(figure, 2, 1, 2, xlabel=_TIME, ylabel=bias_label)
    bias = data["bias_true"] if "bias_true" in data else data["b_true"]
    axes.plot(t, np.broadcast_to(np.rad2deg(bias), t.shape), color=BLUE,
              label="True bias")  # fmt: skip
    axes.plot(t, deg["b_hat"], color=RED, label="Estimated bias")
    legend(axes)
    return deg


def plotExKalmanWavefilterAutopilot(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Plot the autopilot with Kalman wave filtering."""
    with figures(basename, display) as new:
        title = "Discrete-time Kalman wave filtering and PID control"
        _heading_filter(new, data, title, "Rudder bias (deg)")
    return new.figures


def plotExPassiveWavefilterAutopilot(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Plot the autopilot with passive wave filtering.

    Figure 3 shows the yaw rate if it is measured (``sensor_option`` 2).
    """
    gyro = data["sensor_option"] == 2
    sensors = "Yaw angle and yaw rate" if gyro else "Yaw angle only"
    bias_label = "Rate-gyro bias (deg/s)" if gyro else "Rudder bias (deg)"
    t = data["time"]
    with figures(basename, display) as new:
        title = f"Passive wave filtering: {sensors}"
        deg = _heading_filter(new, data, title, bias_label)
        if gyro:
            figure = new(3, "Yaw-rate measurement", (10, 7))
            axes = panel(
                figure,
                2,
                1,
                1,
                ylabel="Yaw rate (deg/s)",
                title="Raw gyro measurement includes wave-frequency motion and bias",
            )
            axes.plot(t, np.rad2deg(data["y_r"]), color="#999999")
            axes = panel(
                figure,
                2,
                1,
                2,
                xlabel=_TIME,
                ylabel="Yaw rate (deg/s)",
                title="Notch and low-pass filtering reveal the LF yaw rate",
            )
            axes.plot(t, deg["r"], color=BLUE, label="True LF yaw rate")
            axes.plot(t, deg["r_hat"], color=RED, label="Filtered gyro rate")
            legend(axes)
    return new.figures


def _scaled(values: Array, scale: float) -> Array:
    """Degrees for the third column (heading), and ``scale`` for the others."""
    values = np.array(values, dtype=float)
    values[:, :2] *= scale
    values[:, 2] = np.rad2deg(values[:, 2]) * scale
    return values


def plotExPassiveWavefilterDP(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Plot the dynamic positioning of ``exPassiveWavefilterDP``.

    Positions, wave-frequency motion, velocities, loads and estimated
    environmental loads are in figures 1 to 5, and the North-East track in
    figure 6.
    """
    t = data["time"]
    full = f"L = {data['L_full']:.2f} m"
    deg = {
        name: _scaled(data[name], 1)
        for name in ("eta", "nu", "eta_w", "y", "eta_hat", "nu_hat", "eta_w_hat")
    }
    deg["eta_command"] = _scaled(data["eta_command"], 1)
    loads = {name: data[name] / 1000 for name in ("b_hat", "tau", "tau_command")}
    b_true = np.broadcast_to(data["b_true"] / 1000, (t.size, 3))
    positions = ("North (m)", "East (m)", "Heading (deg)")
    specs = (
        (
            "Positions and Heading",
            f"Full-scale DP wave filtering: {full}",
            positions,
            (
                (deg["y"], "-", _SILVER, "Measured (LF + WF)"),
                (deg["eta"], "-", BLUE, "True LF"),
                (deg["eta_hat"], "-", RED, "Estimated LF"),
                (deg["eta_command"], "--", BLACK, "Setpoint"),
            ),
        ),
        (
            "Wave-Frequency Motion",
            "Wave-frequency position and heading",
            positions,
            (
                (deg["eta_w"], "-", BLUE, "True WF"),
                (deg["eta_w_hat"], "-", RED, "Estimated WF"),
            ),
        ),
        (
            "Velocities",
            "Body-fixed velocities estimated from position and heading",
            ("Surge u (m/s)", "Sway v (m/s)", "Yaw rate (deg/s)"),
            (
                (deg["nu"], "-", BLUE, "True LF"),
                (deg["nu_hat"], "-", RED, "Estimated LF"),
            ),
        ),
        (
            "Control Loads",
            "DP control forces and moment",
            ("Surge force (kN)", "Sway force (kN)", "Yaw moment (kNm)"),
            (
                (loads["tau_command"], "--", RED, "Command"),
                (loads["tau"], "-", BLUE, "Applied"),
            ),
        ),
        (
            "Environmental Loads",
            "Environmental loads estimated in NED",
            ("North load (kN)", "East load (kN)", "Yaw moment (kNm)"),
            (
                (b_true, "-", BLUE, "True bias"),
                (loads["b_hat"], "-", RED, "Estimated bias"),
            ),
        ),
    )
    with figures(basename, display) as new:
        for number, (name, title, labels, lines) in enumerate(specs, 1):
            figure = new(number, name, (10, 8))
            for dof in range(3):
                axes = panel(figure, 3, 1, dof + 1, ylabel=labels[dof])
                for values, style, color, label in lines:
                    axes.plot(t, values[:, dof], style, color=color, label=label)
                if number == 2:
                    axes.set_xlim(max(0, t[-1] - 100), t[-1])
                if dof == 0:
                    axes.set_title(title)
                    legend(axes)
            axes.set_xlabel("Full-scale time (s)")

        figure = new(6, "North-East track", (8, 8))
        title = f"Full-scale dynamic positioning: {full}"
        axes = panel(
            figure, 1, 1, 1, xlabel="East (m)", ylabel="North (m)", title=title
        )
        for name, color, label in (
            ("y", _SILVER, "GNSS (LF + WF)"),
            ("eta", BLUE, "True LF"),
            ("eta_hat", RED, "Estimated LF"),
        ):
            axes.plot(data[name][:, 1], data[name][:, 0], color=color, label=label)
        eta_ref = data["eta_ref"]
        axes.plot(
            eta_ref[1], eta_ref[0], "x", color=BLACK, markersize=10, label="Setpoint"
        )
        axes.set_aspect("equal", adjustable="datalim")
        legend(axes)
    return new.figures


def plotExPassiveObs(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Bode plot of the observer transfer functions and the wave spectrum."""
    w = data["w"]
    with figures(basename, display) as new:
        figure = new(1, "Passive observer", (9, 7))
        gain = panel(figure, 2, 1, 1, ylabel="Magnitude (dB)", title="Bode diagram")
        phase = panel(figure, 2, 1, 2, xlabel="Frequency (rad/s)", ylabel="Phase (deg)")
        names = ("Surge", "Sway", "Yaw", "Wave spectrum")
        for H, name in zip((*data["H"], data["wave"]), names, strict=True):
            gain.semilogx(w, 20 * np.log10(np.abs(H)), label=name, linewidth=2)
            phase.semilogx(w, np.rad2deg(np.unwrap(np.angle(H))), linewidth=2)
        gain.legend(loc="lower left")
    return new.figures


def plotExOtterEKF(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Plot the Otter propellers, states and estimates of ``exOtterEKF``.

    Figure 1 has the propeller speeds, figure 2 the velocities, positions and
    attitude, and figure 3 the path, speed and course.
    """
    t, x, x_prd, n = data["time"], data["x"], data["x_prd"], data["n"]
    nu, eta = x[:, :6], x[:, 6:12]
    x_hat, y_hat, U_g_hat, chi_hat, omega_hat = x_prd.T
    with figures(basename, display) as new:
        figure = new(1, "Propeller revolutions", (9, 5))
        axes = panel(
            figure, 1, 1, 1, xlabel=_TIME, title="Propeller revolutions (rad/s)"
        )
        axes.plot(t, n[:, 0], color=GREEN, label="$n_1$ left propeller")
        axes.plot(t, n[:, 1], color=BLACK, label="$n_2$ right propeller")
        legend(axes)

        figure = new(2, "Velocities, positions and attitude", (11, 14))
        velocities = ("Surge velocity (m/s)", "Sway velocity (m/s)")
        velocities += ("Heave velocity (m/s)", "Roll rate (deg/s)")
        velocities += ("Pitch rate (deg/s)", "Yaw rate (deg/s)")
        angles = ("Roll angle (deg)", "Pitch angle (deg)", "Yaw angle (deg)")
        for dof, title in enumerate(velocities):
            axes = panel(figure, 6, 2, 2 * dof + 1, title=title)
            axes.plot(t, nu[:, dof] if dof < 3 else np.rad2deg(nu[:, dof]))
            if dof == 2:
                axes.invert_yaxis()  # w is positive downwards
        axes.set_xlabel(_TIME)
        for dof, (title, estimate) in enumerate(
            (("North position (m)", x_hat), ("East position (m)", y_hat))
        ):
            axes = panel(figure, 6, 2, 2 * dof + 2, title=title)
            axes.plot(t, eta[:, dof], label="True")
            axes.plot(t, estimate, label="Estimate")
            legend(axes)
        axes = panel(figure, 6, 2, 6, title="Down position (m)")
        axes.plot(t, eta[:, 2])
        axes.invert_yaxis()
        for dof, title in enumerate(angles):
            axes = panel(figure, 6, 2, 2 * dof + 8, title=title)
            axes.plot(t, np.rad2deg(eta[:, 3 + dof]))
        axes.set_xlabel(_TIME)

        figure = new(3, "Path, speed and course", (10, 8))
        axes = panel(
            figure,
            2,
            2,
            1,
            xlabel="East position (m)",
            ylabel="North position (m)",
            title="North-East positions (m)",
        )
        axes.plot(eta[:, 1], eta[:, 0], "-.", label="True")
        axes.plot(y_hat, x_hat, label="Estimate")
        axes.set_aspect("equal", adjustable="datalim")
        axes.legend(loc="upper left")
        axes = panel(figure, 2, 2, 2, xlabel=_TIME, title="SOG (m/s)")
        axes.plot(t, data["U_g"], "-.", label="True")
        axes.plot(t, U_g_hat, label="Estimate")
        legend(axes)
        axes = panel(figure, 2, 2, 3, xlabel=_TIME, title="Course rate (deg/s)")
        axes.plot(t, np.rad2deg(omega_hat), color=RED, label="Estimate")
        axes.legend(loc="upper left")
        axes = panel(figure, 2, 2, 4, xlabel=_TIME, title="COG (deg)")
        axes.plot(t, np.rad2deg(data["chi"]), "-.", label="True")
        axes.plot(t, np.rad2deg(chi_hat), label="Estimate")
        axes.set_ylim(-20, 25)
        axes.legend(loc="lower left")
    return new.figures
