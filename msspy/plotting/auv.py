"""Plots of the AUV simulations, as in the MSS ``CRAFT/AUV/SIM*.m`` scripts."""

from collections.abc import Mapping
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from ..gnc.guidance import Waypoints
from ..library.kinematics import q2euler
from ._figures import (
    BLUE,
    GREEN,
    RED,
    Figure,
    Figures,
    figures,
    legend,
    panel,
    sea_state,
    stack,
    wave_spectrum,
)

Array = NDArray[np.float64]

_DOF = ("Surge (N)", "Sway (N)", "Heave (N)")
_DOF += ("Roll (N m)", "Pitch (N m)", "Yaw (N m)")


def _velocities(new: Figures, t: Array, nu: Array) -> None:
    """Figure 1: the six generalized velocities."""
    signals = [*nu[:, :3].T, *np.rad2deg(nu[:, 3:6]).T]
    names = ["Surge velocity (m/s)", "Sway velocity (m/s)", "Heave velocity (m/s)"]
    names += ["Roll rate (deg/s)", "Pitch rate (deg/s)", "Yaw rate (deg/s)"]
    panels = stack(new(1, "Generalized velocity", (9, 12)), t, signals, names)
    panels[2].invert_yaxis()  # w is positive downwards


def _depth_and_attitude(
    new: Figures,
    t: Array,
    eta: Array,
    data: Mapping,
    depth_title: str,
    show_depth_setpoint: bool,
    style: str,
) -> None:
    """Figure 2: depth and Euler angles with their setpoints."""
    figure = new(2, "Depth and Euler angles", (9, 11))
    axes = panel(figure, 4, 1, 1, xlabel="Time (s)", title=depth_title)
    if show_depth_setpoint:
        axes.plot(t, eta[:, 2], label="True")
        axes.plot(t, data["z_d"], style, label="Desired")
        legend(axes)
    else:  # 3-D ALOS commands the pitch angle directly
        axes.plot(t, eta[:, 2])
    axes.invert_yaxis()  # Down is positive
    axes = panel(figure, 4, 1, 2, xlabel="Time (s)", title="Roll angle (deg)")
    axes.plot(t, np.rad2deg(eta[:, 3]))
    for row, column, field, title in (
        (3, 4, "theta_d", "Pitch angle (deg)"),
        (4, 5, "psi_d", "Yaw angle (deg)"),
    ):
        axes = panel(figure, 4, 1, row, xlabel="Time (s)", title=title)
        axes.plot(t, np.rad2deg(eta[:, column]), label="True")
        axes.plot(t, np.rad2deg(data[field]), style, label="Desired")
        legend(axes)


def _currents(new: Figures, t: Array, nu: Array, current: Array, betaVc: Array) -> None:
    """Figure 4: vehicle and ocean current velocities, and the current direction."""
    figure = new(4, "Ocean currents", (9, 8))
    axes = panel(figure, 3, 1, 1, xlabel="Time (s)")
    axes.plot(
        t, np.hypot(nu[:, 0], nu[:, 1]), label="Vehicle BODY horizontal speed (m/s)"
    )
    axes.plot(
        t,
        np.hypot(current[:, 0], current[:, 1]),
        label="Current BODY horizontal speed (m/s)",
    )
    legend(axes)
    axes = panel(figure, 3, 1, 2, xlabel="Time (s)")
    axes.plot(t, nu[:, 2], label="Vehicle heave velocity (m/s)")
    axes.plot(t, current[:, 2], label="Current BODY heave velocity (m/s)")
    axes.invert_yaxis()
    legend(axes)
    axes = panel(figure, 3, 1, 3, xlabel="Time (s)")
    axes.plot(t, np.rad2deg(betaVc), color=RED, label="Ocean current direction (deg)")
    legend(axes)


def _crab_angles(
    new: Figures, t: Array, nu: Array, eta: Array, current: Array, alos: Array
) -> None:
    """Figure 5: crab angles, angle of attack, sideslip and tracking errors."""
    u, v, w = nu[:, :3].T
    uc, vc, wc = current.T
    phi, theta = eta[:, 3], eta[:, 4]
    U = np.sqrt(u**2 + v**2 + w**2)
    cross = v * np.sin(phi) + w * np.cos(phi)
    argument = (u * np.sin(theta) - cross * np.cos(theta)) / np.maximum(
        U, np.finfo(float).eps
    )
    alpha_c = theta - np.arcsin(np.clip(argument, -1, 1))
    beta_c = np.arctan2(
        v * np.cos(phi) - w * np.sin(phi),
        u * np.cos(theta) + cross * np.sin(theta),
    )
    alpha = np.arctan2(w - wc, u - uc)
    beta = np.arctan2(v - vc, np.hypot(u - uc, w - wc))

    figure = new(5, "Crab angles", (9, 10))
    for row, signals, names, title in (
        (
            1,
            (alpha, alpha_c, alos[:, 2]),
            (
                r"$\alpha$ Angle of attack (AoA)",
                r"$\alpha_c$ Vertical crab angle",
                r"$\alpha_c$ ALOS estimate",
            ),
            "Vertical crab angle and AoA (deg)",
        ),
        (
            2,
            (beta, beta_c, alos[:, 3]),
            (
                r"$\beta$ Sideslip angle (SSA)",
                r"$\beta_c$ Horizontal crab angle",
                r"$\beta_c$ ALOS estimate",
            ),
            "Horizontal crab angle and SSA (deg)",
        ),
    ):
        axes = panel(figure, 3, 1, row, xlabel="Time (s)", title=title)
        for signal, name, color in zip(signals, names, (GREEN, BLUE, RED), strict=True):
            axes.plot(t, np.rad2deg(signal), color=color, label=name)
        legend(axes)
    axes = panel(figure, 3, 1, 3, xlabel="Time (s)", title="Tracking errors (m)")
    axes.plot(t, alos[:, 0], label=r"Cross-track error $y_e^p$")
    axes.plot(t, alos[:, 1], label=r"Vertical-track error $z_e^p$")
    legend(axes)


def _positions_2d(new: Figures, eta: Array, wpt: Waypoints, depth_limit: float) -> None:
    """Figure 6: North-East and Down-East paths with the waypoints."""
    figure = new(6, "2-D positions", (9, 9))
    for row, column, points, label, limit in (
        (1, 0, wpt.x, "North", None),
        (2, 2, wpt.z, "Down", depth_limit),
    ):
        axes = panel(
            figure,
            2,
            1,
            row,
            xlabel="East",
            ylabel=label,
            title=f"{label}-East plot (m)",
        )
        axes.plot(eta[:, 1], eta[:, column], label="Actual path")
        axes.plot(wpt.y, points, "x", color=RED, markersize=10, label="Waypoints")
        if limit is None:  # show at least 0 to 2500 m East
            axes.update_datalim([(0, wpt.x[0]), (2500, wpt.x[0])])
            axes.autoscale_view()
            axes.set_aspect("equal", adjustable="datalim")
        else:
            axes.set(xlim=(0, 2500), ylim=(limit, 0))  # Down is positive
    legend(axes)


def _positions_3d(new: Figures, eta: Array, wpt: Waypoints) -> None:
    """Figure 7: the path and the waypoints in 3-D, with Down downwards."""
    figure = new(7, "3-D position", (9, 8))
    axes = figure.add_subplot(projection="3d")
    axes.plot(eta[:, 1], eta[:, 0], eta[:, 2], label="Actual path")
    axes.plot(wpt.y, wpt.x, wpt.z, "o", color=RED, markersize=8, label="Waypoints")
    axes.set(
        xlabel="East",
        ylabel="North",
        zlabel="Down",
        title="North-East-Down plot (m)",
    )
    axes.invert_zaxis()
    axes.view_init(elev=30, azim=-115)  # MATLAB view(-25, 30)
    legend(axes)


def plotSIMdsrv(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Plot the depth control of ``SIMdsrv``."""
    t, x = data["time"], data["x"]
    with figures(basename, display) as new:
        figure = new(1, "Stern rudder", (9, 4))
        axes = panel(
            figure,
            1,
            1,
            1,
            xlabel="Time (s)",
            title=r"Stern rudder angle $\delta_s$ (deg)",
        )
        axes.plot(t, np.rad2deg(data["delta_s"]))

        figure = new(2, "States", (11, 7))
        axes = panel(figure, 2, 2, 1, xlabel="Time (s)", title="Heave velocity (m/s)")
        axes.plot(t, x[:, 0])
        axes.invert_yaxis()  # w is positive downwards
        axes = panel(figure, 2, 2, 2, xlabel="Time (s)", title="Pitch rate q (deg/s)")
        axes.plot(t, np.rad2deg(x[:, 1]))
        axes = panel(
            figure, 2, 2, 3, xlabel="Time (s)", title=r"Pitch angle $\theta$ (deg)"
        )
        axes.plot(t, np.rad2deg(x[:, 4]), label="True")
        axes.plot(t, np.rad2deg(data["theta_d"]), label="Desired")
        legend(axes)
        axes = panel(figure, 2, 2, 4, xlabel="Time (s)", title="Depth z (m)")
        axes.plot(t, x[:, 3], label="True")
        axes.plot(t, data["z_d"], label="Desired")
        axes.invert_yaxis()
        legend(axes)
    return new.figures


def plotSIMnpsauv(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Plot the output of ``SIMnpsauv``; figures 5 to 7 are for 3-D ALOS."""
    t, x = data["time"], data["x"]
    nu, eta, u_actual = x[:, :6], x[:, 6:12], x[:, 12:17]
    u_com, current = data["u_com"], data["current"]
    alos3D = data["ControlFlag"] == 2
    with figures(basename, display) as new:
        _velocities(new, t, nu)
        _depth_and_attitude(new, t, eta, data, "Down position (m)", not alos3D, "-")

        figure = new(3, "Control signals", (9, 12))
        for i, title in enumerate(
            (
                r"Rudder $\delta_r$ (deg)",
                r"Stern-plane $\delta_s$ (deg)",
                r"Port bow plane $\delta_{bp}$ (deg)",
                r"Starboard bow plane $\delta_{bs}$ (deg)",
                "Propeller speed n (rpm)",
            )
        ):
            scale = 180 / np.pi if i < 4 else 1
            axes = panel(figure, 5, 1, i + 1, xlabel="Time (s)", title=title)
            axes.plot(t, scale * u_actual[:, i], label="Actual")
            axes.plot(t, scale * u_com[:, i], label="Commanded")
            legend(axes)

        _currents(new, t, nu, current, data["betaVc"])
        if alos3D:
            _crab_angles(new, t, nu, eta, current, data["alos"])
            _positions_2d(new, eta, data["wpt"], 250)
            _positions_3d(new, eta, data["wpt"])
    return new.figures


def plotSIMremus100(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Plot the output of ``SIMremus100``.

    Figures 5 and 7 are for 3-D ALOS, figure 6 for 2.5-D and 3-D ALOS, and
    figures 9 to 11 show the wave loads of a run with waves.
    """
    t, x = data["time"], data["x"]
    nu, ui, current = x[:, :6], data["ui"], data["current"]
    if data["KinematicsFlag"] == 1:
        eta = x[:, 6:12]
    else:  # quaternions to Euler angles
        angles = [q2euler(quat) for quat in x[:, 9:13]]
        eta = np.column_stack((x[:, 6:9], np.array(angles)))
    ControlFlag = data["ControlFlag"]
    with figures(basename, display) as new:
        _velocities(new, t, nu)
        _depth_and_attitude(
            new, t, eta, data, "Heave position (m)", ControlFlag != 4, "-."
        )

        figure = new(3, "Control signals", (9, 8))
        for i, title in enumerate(
            (
                r"Rudder command $\delta_r$ (deg)",
                r"Stern-plane command $\delta_s$ (deg)",
                "Propeller speed command n (rpm)",
            )
        ):
            axes = panel(figure, 3, 1, i + 1, xlabel="Time (s)", title=title)
            axes.plot(t, np.rad2deg(ui[:, i]) if i < 2 else ui[:, i])

        _currents(new, t, nu, current, data["betaVc"])
        if ControlFlag == 4:
            _crab_angles(new, t, nu, eta, current, data["alos"])
        if ControlFlag in (3, 4):
            _positions_2d(new, eta, data["wpt"], 150)
        if ControlFlag == 4:
            _positions_3d(new, eta, data["wpt"])

        if "tau_wave1" in data:
            for number, field, name in (
                (9, "tau_wave1", "First-order wave excitation at CO"),
                (10, "tau_wave2", "Second-order mean drift at CO"),
            ):
                figure = new(number, name, (11, 9))
                figure.suptitle(name)
                for i, label in enumerate(_DOF):
                    axes = panel(figure, 3, 2, i + 1, xlabel="Time (s)", ylabel=label)
                    axes.plot(t, data[field][:, i])
            figure = new(11, "Wave elevation", (9, 4))
            axes = panel(
                figure,
                1,
                1,
                1,
                xlabel="Time (s)",
                ylabel="Elevation (m)",
                title=(
                    f"Incident wave elevation, $H_s$ = {data['Hs']:.2f} m, "
                    f"$T_p$ = {2 * np.pi / data['w0']:.2f} s"
                ),
            )
            axes.plot(t, data["waveElevation"])
    return new.figures


def plotSIMlauvMarie(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Plot the output of ``SIMlauvMarie``; figures 5 to 7 are for 3-D ALOS."""
    t, x, tau = data["time"], data["x"], data["tau"]
    nu, eta, current = x[:, :6], x[:, 6:12], data["current"]
    environment = data["environment"]
    alos3D = data["ControlFlag"] == 2
    with figures(basename, display) as new:
        _velocities(new, t, nu)
        _depth_and_attitude(new, t, eta, data, "Down position (m)", not alos3D, "-.")

        figure = new(3, "Control forces and moments", (9, 8))
        for row, column, title in (
            (1, 0, "Surge force (N)"),
            (2, 4, "Pitch moment (N m)"),
            (3, 5, "Yaw moment (N m)"),
        ):
            axes = panel(figure, 3, 1, row, xlabel="Time (s)", title=title)
            axes.plot(t, tau[:, column])

        _currents(new, t, nu, current, data["betaVc"])
        if alos3D:
            _crab_angles(new, t, nu, eta, current, data["alos"])
            _positions_2d(new, eta, data["wpt"], 250)
            _positions_3d(new, eta, data["wpt"])

        for number, field, name in (
            (8, "tau_wave1", "Depth-attenuated generalized 1st-order wave forces"),
            (9, "tau_wave2", "Generalized 2nd-order mean wave-drift loads"),
        ):
            figure = new(number, name, (10, 12))
            figure.suptitle(f"{name} for\n{sea_state(environment)}")
            stack(figure, t, data[field].T, _DOF, legends=True)

        figure = new(10, "Wave spectrum and elevation", (10, 8))
        wave_spectrum(panel(figure, 2, 1, 1), environment)
        axes = panel(
            figure,
            2,
            1,
            2,
            xlabel="Time (s)",
            ylabel="m",
            title=f"Wave elevation for wave direction {sea_state(environment)}",
        )
        axes.plot(t, data["waveElevation"], color=BLUE)
    return new.figures
