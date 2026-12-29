"""BlueROV2 waypoint simulations, ported from MSS ``CRAFT/ROV/SIM*.m``.

Heading follows the waypoints with adaptive line-of-sight guidance, and depth a
time schedule, in waves and a steady ocean current. Each function returns a
dictionary of time histories, with one row per sample and angles in radians.
The figures of ``SIMname`` are drawn by ``plotSIMname``, in this module.

The waves are drawn from ``rng``, by default a generator seeded with 1.
"""

from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from .._simulation import UniformSource, records, time_vector
from ..gnc.guidance import ALOSpsi, Waypoints
from ..gnc.reference_models import LOSobserver
from ..gnc.utils import sat, satlim
from ..library.currents import oceanCurrents
from ..library.kinematics import Rzyx, ssa
from ..library.numerical_methods import invQR, rk4
from ..library.plotting import RED, Figure, figures, legend, panel
from ..library.wave_response import waveDriftRAO, waveForceRAO, waveInitialization
from . import MatlabRng, run_module
from .rov import blueROV2, blueROV2Heavy

_DEPTH_TIME = np.array([0.0, 20, 105, 150, 220])
_DEPTH_COMMAND = np.array([1.4, 1.4, 6, 6, 2.3])


def _depth_reference(t: np.ndarray, blendTime: float) -> tuple:
    """Return ``(z, zdot)`` from trapezoidal depth rates between the commands."""
    z = np.full(t.shape, _DEPTH_COMMAND[0])
    zdot = np.zeros(t.shape)
    for j in range(_DEPTH_TIME.size - 1):
        duration = _DEPTH_TIME[j + 1] - _DEPTH_TIME[j]
        blend = min(blendTime, duration / 2)
        speed = (_DEPTH_COMMAND[j + 1] - _DEPTH_COMMAND[j]) / (duration - blend)
        elapsed = np.clip(t - _DEPTH_TIME[j], 0, duration)

        rampUp = np.minimum(elapsed, blend)
        cruise = np.clip(elapsed - blend, 0, duration - 2 * blend)
        remainingRamp = np.minimum(duration - elapsed, blend)
        z = z + speed * (
            cruise + (rampUp**2 + blend**2 - remainingRamp**2) / (2 * blend)
        )
        zdot = zdot + speed * np.minimum(rampUp, remainingRamp) / blend
    return z, zdot


def _simulate(
    vehicle: blueROV2 | blueROV2Heavy,
    allocationAxes: list,
    T_final: float,
    rng: UniformSource | None,
) -> dict:
    """Run the waypoint mission; roll and pitch are controlled if allocated."""
    rng = np.random.default_rng(1) if rng is None else rng
    h = 0.05
    tau1 = 0.9
    wpt = Waypoints(x=[0, 0, 9, 16, 16], y=[0, 9, 19, 19, 0])
    depthBlendTime = 6
    Vc, betaVc, vD_c = 0.06, np.deg2rad(30), 0.02

    environment = {
        "Hs": 0.20,
        "w0": 3,
        "beta_wave": np.deg2rad(75),
        "spectrumType": "JONSWAP",
        "spreadingFlag": True,
        "numFreqIntervals": 100,
        "numDirections": 24,
    }
    RAO_update_period = 0.1

    psi = np.arctan2(wpt.y[1] - wpt.y[0], wpt.x[1] - wpt.x[0])
    x = np.array([0.2, 0, 0, 0, 0, 0, wpt.x[0], wpt.y[0], _DEPTH_COMMAND[0], 0, 0, psi])

    _, vessel, B = vehicle(x, np.zeros(6), Vc, betaVc, vD_c, environment["w0"])
    environment, waveModel = waveInitialization(vessel, environment, rng=rng)
    RAO_update_steps = max(1, int(RAO_update_period / h + 0.5))
    Vr = np.hypot(Vc, vD_c)
    gammaVc = np.arctan2(vD_c, Vc)

    nThrusters = B.shape[1]
    B_c = B[allocationAxes]
    B_inv = B_c.T @ invQR(B_c @ B_c.T)

    k_pos, k_neg = 0.01466, 0.01169
    rpm_min, rpm_max = -3464.7, 3533.4

    M = vessel["M"]
    main = vessel["main"]
    w_d = z_int = 0.0
    Kp_z, T_z, k_grad = 0.09, 60, 1.2
    Kp_w = 2.0 * M[2, 2]
    netBuoyancy = main["g"] * (main["rho"] * main["nabla"] - main["m"])

    Delta_h, gamma_h, R_switch, K_f = 3, 0.025, 1.5, 0.4
    r_max = np.deg2rad(30)
    psi_d, r_d, psi_int = psi, 0.0, 0.0
    wn_psi, zeta_psi = 2.5, 1.0
    Kp_psi = M[5, 5] * wn_psi**2
    Kd_psi = M[5, 5] * 2 * zeta_psi * wn_psi
    Ki_psi = 0.08 * Kp_psi * wn_psi
    wn_attitude, zeta_attitude = 2.5, 1.0
    Kp_attitude = np.array([M[3, 3], M[4, 4]]) * wn_attitude**2
    Kd_attitude = np.array([M[3, 3], M[4, 4]]) * 2 * zeta_attitude * wn_attitude
    levelling = 3 in allocationAxes and 4 in allocationAxes

    t = time_vector(T_final, h)
    z_ref = np.interp(t, _DEPTH_TIME, _DEPTH_COMMAND)
    z_d, zdot_d = _depth_reference(t, depthBlendTime)
    data = records(
        t,
        z_ref=1,
        z_d=1,
        psi_d=1,
        y_e=1,
        x=12,
        tau_cmd=6,
        tau_wave1=6,
        tau_wave2=6,
        rpm_cmd=nThrusters,
        rpm=nThrusters,
    )
    data["z_ref"][:], data["z_d"][:] = z_ref, z_d

    currents, guidance = oceanCurrents(), ALOSpsi()
    for i in range(t.size):
        nu, eta = x[:6], x[6:]
        phi, theta, psi = eta[3:]
        R = Rzyx(phi, theta, psi)

        e_z = eta[2] - z_d[i]
        alpha_z = zdot_d[i] - Kp_z * (e_z + z_int / T_z)
        sigma = R[2] @ np.array([nu[0], nu[1], w_d]) - alpha_z
        gradJ = sigma * R[2, 2]
        nu_c, _ = currents(Vr, betaVc, gammaVc, eta[3:], nu[3:])
        tau3 = (
            netBuoyancy * R[2, 2]
            + vessel["D"][2, 2] * (w_d - nu_c[2])
            + Kp_w * (w_d - nu[2])
        )

        psi_ref, y_e, _, _ = guidance(
            eta[0], eta[1], Delta_h, gamma_h, h, R_switch, wpt
        )
        e_psi = ssa(psi - psi_d)
        tau6 = -Kp_psi * e_psi - Kd_psi * (nu[5] - r_d) - Ki_psi * psi_int
        tau4 = tau5 = 0.0
        if levelling:
            tau4, tau5 = -Kp_attitude * [phi, theta] - Kd_attitude * nu[3:5]

        tau_cmd = np.array([tau1, 0, tau3, tau4, tau5, tau6])
        thrust_cmd = B_inv @ tau_cmd[allocationAxes]
        k = np.where(thrust_cmd < 0, k_neg, k_pos)
        rpm_cmd = 60 * np.sign(thrust_cmd) * np.sqrt(np.abs(thrust_cmd) / k)
        rpm = satlim(rpm_cmd, rpm_min, rpm_max)
        n = rpm / 60
        tau = B @ (k * n * np.abs(n))

        if i % RAO_update_steps == 0:
            U = np.array([np.cos(psi), np.sin(psi)]) @ R[:2] @ nu[:3]
            tau_wave1, _, waveModel = waveForceRAO(
                t[i], waveModel, U, psi, environment["beta_wave"], eta[2]
            )
            tau_wave2, _ = waveDriftRAO(
                waveModel, psi, environment["beta_wave"], eta[2]
            )

        for name, value in (
            ("psi_d", psi_d),
            ("y_e", y_e),
            ("x", x),
            ("tau_cmd", tau_cmd),
            ("tau_wave1", tau_wave1),
            ("tau_wave2", tau_wave2),
            ("rpm_cmd", rpm_cmd),
            ("rpm", rpm),
        ):
            data[name][i] = value

        tau_ext = tau + tau_wave1 + tau_wave2
        x = rk4(
            lambda x, *a: vehicle(x, *a)[0],
            h,
            x,
            tau_ext,
            Vc,
            betaVc,
            vD_c,
            environment["w0"],
        )
        z_int = z_int + h * e_z
        w_d = w_d - h * k_grad * gradJ
        psi_d, r_d = LOSobserver(psi_d, r_d, psi_ref, h, K_f)
        r_d = sat(r_d, r_max)
        psi_int = psi_int + h * e_psi
    data["wpt"] = wpt
    return data


def SIMblueROV2(T_final: float = 250, *, rng: UniformSource | None = None) -> dict:
    """Waypoint and depth control of the BlueROV2 with six thrusters.

    Fields: ``time``, ``z_ref``, ``z_d``, ``psi_d``, ``y_e``, ``x = [nu, eta]``,
    ``tau_cmd``, ``tau_wave1``, ``tau_wave2``, ``rpm_cmd`` and ``rpm``, and the
    waypoints ``wpt``.

    Parameters
    ----------
    T_final
        Simulated time (s).

    MATLAB documentation
    --------------------
    From ``CRAFT/ROV/SIMblueROV2.m``:

    SIMblueROV2 simulates BlueROV2 with gradient-based depth control and
    horizontal ALOS waypoint following in an ocean current and directional waves.
    The controllers command body-fixed heave force and yaw moment. A constant
    surge force drives the vehicle along the path. The requested wrench is
    allocated to six T200 thrusters using a minimum-norm right inverse.
    The command is [X_d 0 Z_d 0 0 N_d]' in [X Y Z K M N] order. The allocator
    uses the five independent axes [1 2 3 4 6]. The applied pitch moment is
    determined by the full thruster geometry.

    SIMblueROV2 plots depth and heading tracking, the North-East path, body
    velocities, Euler angles, total wave loads, and commanded and applied
    thruster speeds. It also displays a vehicle photograph and particulars.
    The six figures are arranged in two rows across the screen.
    Each row of simdata stores:
      [z_ref z_d psi_d y_e x' tau_cmd' tau_wave1' tau_wave2' rpm_cmd' rpm']
    The first two columns store the linear depth schedule and the eased depth
    setpoint. The 12-state x and 6-DOF loads use the order given by blueROV2.

    Reference:
      T. I. Fossen (2023). An Adaptive Line-of-Sight (ALOS) Guidance Law for
      Path Following of Aircraft and Marine Craft. IEEE Transactions on
      Control Systems Technology, 31(6), 2887-2894.

    Original author: Thor I. Fossen
    Date:      2026-12-02
    """
    return _simulate(blueROV2(), [0, 1, 2, 3, 5], T_final, rng)


def SIMblueROV2Heavy(T_final: float = 250, *, rng: UniformSource | None = None) -> dict:
    """Waypoint and depth control of the BlueROV2 Heavy with eight thrusters.

    Roll and pitch are kept level. The fields are those of ``SIMblueROV2``.

    Parameters
    ----------
    T_final
        Simulated time (s).

    MATLAB documentation
    --------------------
    From ``CRAFT/ROV/SIMblueROV2Heavy.m``:

    SIMblueROV2Heavy simulates BlueROV2 Heavy with gradient-based depth control and
    horizontal ALOS waypoint following in an ocean current and directional waves.
    The controllers command body-fixed heave force and roll, pitch, and yaw
    moments. A constant surge force drives the vehicle along the path. The wrench is
    allocated to eight T200 thrusters using a minimum-norm right inverse.
    The command is [X_d 0 Z_d K_d M_d N_d]' in [X Y Z K M N] order. The
    allocator uses all six axes. Roll and pitch PD feedback keeps the vehicle
    level during the dive and ascent. The full wrench is achieved before
    individual thruster saturation.

    SIMblueROV2Heavy plots depth and heading tracking, the North-East path, body
    velocities, Euler angles, total wave loads, and commanded and applied
    thruster speeds. It also displays a vehicle photograph and particulars.
    The six figures are arranged in two rows across the screen.
    Each row of simdata stores:
      [z_ref z_d psi_d y_e x' tau_cmd' tau_wave1' tau_wave2' rpm_cmd' rpm']
    The first two columns store the linear depth schedule and the eased depth
    setpoint. The 12-state x and 6-DOF loads use the order given by blueROV2Heavy.

    References:
      M. Skaldebo, H. B. Amundsen, B. Su, and E. Kelasidi (2023). Modeling of
      Remotely Operated Vehicle (ROV) Operations for Aquaculture. IEEE ICMA,
      pp. 705-712. https://doi.org/10.1109/ICMA57826.2023.10215600
      T. I. Fossen (2023). An Adaptive Line-of-Sight (ALOS) Guidance Law for
      Path Following of Aircraft and Marine Craft. IEEE Transactions on
      Control Systems Technology, 31(6), 2887-2894.

    Original author: Thor I. Fossen
    Date:      2026-12-03
    """
    return _simulate(blueROV2Heavy(), [0, 1, 2, 3, 4, 5], T_final, rng)


Array = NDArray[np.float64]

_VELOCITIES = ("Surge u (m/s)", "Sway v (m/s)", "Heave w (m/s)")
_VELOCITIES += ("Roll rate p (deg/s)", "Pitch rate q (deg/s)", "Yaw rate r (deg/s)")
_LOADS = ("Surge force (N)", "Sway force (N)", "Heave force (N)")
_LOADS += ("Roll moment (N m)", "Pitch moment (N m)", "Yaw moment (N m)")


def _components(
    figure: Figure, t: Array, signals: Array, labels: Sequence[str]
) -> None:
    """Translational components on the left and rotational ones on the right."""
    for dof, index in enumerate((1, 3, 5, 2, 4, 6)):
        axes = panel(figure, 3, 2, index, ylabel=labels[dof])
        axes.plot(t, signals[:, dof])
        if index >= 5:
            axes.set_xlabel("Time (s)")


def _plot(
    data: Mapping, basename: str | Path | None, display: bool, vehicle: str
) -> dict[int, Figure]:
    t, x, rpm = data["time"], data["x"], data["rpm"]
    nu, eta, wpt = x[:, :6], x[:, 6:12], data["wpt"]
    with figures(basename, display) as new:
        figure = new(1, f"{vehicle} Depth and Path Following", (11, 5))
        axes = panel(figure, 1, 2, 1, xlabel="Time (s)", ylabel="Depth (m)")
        axes.plot(t, eta[:, 2], label="Actual depth")
        axes.plot(t, data["z_d"], "--", label="Depth setpoint")
        axes.invert_yaxis()
        legend(axes)
        axes = panel(figure, 1, 2, 2, xlabel="East (m)", ylabel="North (m)")
        axes.plot(eta[:, 1], eta[:, 0], label="Actual path")
        axes.plot(wpt.y, wpt.x, "o--", color=RED, label="Waypoint path")
        axes.set_aspect("equal", adjustable="datalim")
        legend(axes)

        signals = np.column_stack((nu[:, :3], np.rad2deg(nu[:, 3:])))
        figure = new(3, f"{vehicle} Body Velocities", (11, 9))
        _components(figure, t, signals, _VELOCITIES)
        figure.axes[2].invert_yaxis()  # w is positive downwards

        figure = new(4, f"{vehicle} Euler Angles and Heading Tracking", (9, 8))
        angles = np.rad2deg(eta[:, 3:6])
        for row, label in enumerate(("Roll (deg)", "Pitch (deg)", "Heading (deg)")):
            axes = panel(figure, 3, 1, row + 1, ylabel=label)
            axes.plot(t, angles[:, row], label="Actual heading" if row == 2 else None)
        axes.plot(t, np.rad2deg(data["psi_d"]), "--", label="Desired ALOS heading")
        axes.set_xlabel("Time (s)")
        legend(axes)

        _components(
            new(5, f"{vehicle} Total Wave Loads", (11, 9)),
            t,
            data["tau_wave1"] + data["tau_wave2"],
            _LOADS,
        )

        n = rpm.shape[1]
        rows = (n + 1) // 2
        figure = new(6, f"{vehicle} Thruster Speeds", (11, 2.5 * rows + 1))
        for j in range(n):
            axes = panel(figure, rows, 2, j + 1, ylabel=f"Thruster {j + 1} (rpm)")
            axes.plot(t, rpm[:, j], label="Applied")
            axes.plot(t, data["rpm_cmd"][:, j], "--", label="Commanded")
            if j == 0:
                legend(axes)
            if j >= n - 2:
                axes.set_xlabel("Time (s)")
    return new.figures


def plotSIMblueROV2(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Plot the output of ``SIMblueROV2``."""
    return _plot(data, basename, display, "BlueROV2")


def plotSIMblueROV2Heavy(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Plot the output of ``SIMblueROV2Heavy``."""
    return _plot(data, basename, display, "BlueROV2 Heavy")


# Starting values of the command line, where they differ from the
# defaults of the functions
SETTINGS = {
    # the same waves as MATLAB
    "SIMblueROV2": {"rng": lambda: MatlabRng(1)},
    "SIMblueROV2Heavy": {"rng": lambda: MatlabRng(1)},
}


if __name__ == "__main__":
    raise SystemExit(run_module(__name__))
