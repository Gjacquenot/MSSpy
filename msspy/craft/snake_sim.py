"""Closed-loop Eelume simulation, ported from MSS ``CRAFT/SNAKE/SIMeelume.m``.

The base pose and the joint angles are controlled by quaternion and joint PID
feedback with weighted pseudoinverse control allocation, in an ocean current.
The figures are drawn by ``plotSIMeelume``. ``animateSIMeelume`` replays the
robot, which MATLAB draws while it simulates.

Simulation by Henrik M. Schmidt-Didlaukies.
"""

from collections.abc import Callable, Mapping
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from ..gnc.utils import sat
from ..library.animation import FuncAnimation, replay
from ..library.kinematics import Rquat, Tquat, q2euler, quatprod
from ..library.numerical_methods import euler2
from ..library.plotting import BLUE, ORANGE, Figure, figures, legend, panel
from . import run_module
from .snake import eelume, eelumeLinkPoses, eelumeThrusterMatrix

Array = NDArray[np.float64]

_R2 = np.sqrt(2) / 2

# Setpoint times (s), and the position, attitude and joint angles from then on
_T_S = np.array([0, 100, 200, 300, 400])
_POS_S = np.array([[0, 0, 0, 0, 10], [1, 0, 0, 0, 0], [0, 0, 1, 0, 0]], dtype=float)
_QUAT_S = np.array(
    [[_R2, 1, -_R2, 1, 1], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [_R2, 0, _R2, 0, 0]]
)
_THETA_S = np.zeros((8, 5))
_THETA_S[0::2, 0] = np.pi / 4
_THETA_S[1::2, 2] = np.pi / 4


def _conjugate(q: Array) -> Array:
    return np.concatenate(([q[0]], -q[1:]))


def SIMeelume(T_final: float = 500) -> dict:
    """Pose and joint control of the Eelume snake robot.

    The time step is 5 ms. The default run takes several minutes.

    Return a dictionary with the fields of the MATLAB structure: ``time``,
    ``state`` (see ``eelume``), ``positionReference``, ``quaternionReference``,
    ``jointReference``, ``integralError``, ``appliedInput`` and
    ``hysteresisMode``. Samples are rows.

    Parameters
    ----------
    T_final
        Simulated time (s).

    MATLAB documentation
    --------------------
    From ``CRAFT/SNAKE/SIMeelume.m``:

    SIMeelume simulates the nine-link Eelume underwater robot in an ocean
    current. The base pose and joint angles are controlled by quaternion
    and joint PID feedback with weighted pseudoinverse control allocation.

    SIMeelume(T_final, draw, showPlots) sets the duration in seconds and
    enables or disables live animation and result plots. The defaults are
    500 s, true, and true. Use [] to keep an argument's default.

    data = SIMeelume(10, false, false) runs for 10 s without graphics.
    The returned time histories include time, state (see eelume), position,
    quaternion and joint references, integral errors, applied inputs, and
    the quaternion controller's hysteresis mode. Samples occupy rows.

    Original author: Henrik M. Schmidt-Didlaukies
    Date:   2024-08-14
    Revisions:
      2026-12-01: Integrated the simulation with the MSS toolbox.

    See also eelume.
    """
    if np.ndim(T_final) != 0 or not (np.isfinite(T_final) and T_final >= 0):
        raise ValueError("T_final must be a finite nonnegative number")

    h = 0.005
    Vc = 0.3  # horizontal current speed (m/s)
    betaVc = np.deg2rad(170)  # current azimuth (rad)
    vD_c = 0  # downward current speed (m/s)

    kc = eelume()
    idx = kc["index"]
    n_joints = kc["n_joints"]
    pos_b = np.zeros(3)
    quat_b = np.array([1.0, 0, 0, 0])
    theta = np.zeros(n_joints)
    x = np.concatenate((np.zeros(6 + n_joints), pos_b, quat_b, theta))

    # Base and joint PID gains and limits
    k_p_b = np.array([70, 70, 70, 100, 500, 500])
    k_i_b = np.array([10, 10, 10, 10, 20, 20])
    k_d_b = np.array([100, 100, 100, 50, 150, 150])
    z_b_max = [30, 30, 30, 5, 40, 40]
    f_pid_b_max = 100 * np.ones(6)
    k_p_j = np.array([250, 250, 500, 500, 500, 500, 250, 250])
    k_i_j = np.array([10, 10, 20, 20, 20, 20, 10, 10])
    k_d_j = np.array([100, 100, 200, 200, 200, 100, 100, 100])
    z_j_max = [10, 10, 15, 15, 15, 15, 10, 10]
    f_pid_j_max = 80 * np.ones(n_joints)

    z = np.zeros(6 + n_joints)
    z_max = np.concatenate((z_b_max, z_j_max))
    hysteresis_width = 0.1
    hysteresis_mode = 1

    W_j = 10  # weight of the joint torques in the control allocation
    jointAllocation = np.vstack((np.zeros((6, n_joints)), np.eye(n_joints)))
    jointAllocation /= np.sqrt(W_j)

    # Reference filter states, time constants and quaternion hysteresis
    pos_d = pos_b
    quat_d = quat_b
    theta_d = theta
    T = 30
    Tq = 0.4 * T
    hysteresis_width_f = 0.1
    hysteresis_mode_f = 1

    N = int(np.floor(T_final / h * (1 + 4 * np.finfo(float).eps))) + 1
    data = {
        "time": h * np.arange(N),
        "state": np.zeros((N, x.size)),
        "positionReference": np.zeros((N, 3)),
        "quaternionReference": np.zeros((N, 4)),
        "jointReference": np.zeros((N, n_joints)),
        "integralError": np.zeros((N, z.size)),
        "appliedInput": np.zeros((N, n_joints + kc["n_thrusters"])),
        "hysteresisMode": np.zeros(N),
    }

    for i, t in enumerate(data["time"]):
        nu_b = x[:6]
        theta_dot = x[idx["jointRate"]]
        pos_b = x[idx["position"]]
        quat_b = x[idx["quaternion"]]
        theta = x[idx["jointAngle"]]

        # Pose and joint feedback
        pos_e = Rquat(quat_b).T @ (pos_b - pos_d)
        quat_e = quatprod(_conjugate(quat_d), quat_b)
        if hysteresis_mode * quat_e[0] <= -hysteresis_width:
            hysteresis_mode = -hysteresis_mode
        baseError = np.concatenate((pos_e, hysteresis_mode * quat_e[1:]))
        jointError = theta - theta_d
        f_pid_b = sat(-k_p_b * baseError - k_i_b * z[:6] - k_d_b * nu_b, f_pid_b_max)
        f_pid_j = sat(
            -k_p_j * jointError - k_i_j * z[6:] - k_d_j * theta_dot, f_pid_j_max
        )

        # SVD pseudoinverse: the rank depends on the joint configuration
        B = np.hstack((jointAllocation, eelumeThrusterMatrix(theta, kc)))
        rcond = max(B.shape) * np.finfo(float).eps  # the MATLAB tolerance
        u = np.linalg.pinv(B, rcond=rcond) @ np.concatenate((f_pid_b, f_pid_j))
        u[:n_joints] /= np.sqrt(W_j)
        xdot, uApplied = eelume(x, u, kc, Vc, betaVc, vD_c)

        data["state"][i] = x
        data["positionReference"][i] = pos_d
        data["quaternionReference"][i] = quat_d
        data["jointReference"][i] = theta_d
        data["integralError"][i] = z
        data["appliedInput"][i] = uApplied
        data["hysteresisMode"][i] = hysteresis_mode
        if i == N - 1:
            break

        # Euler integration, keeping the quaternion on the unit sphere
        x = euler2(xdot, x, h)
        q = x[idx["quaternion"]]
        x[idx["quaternion"]] = q / np.linalg.norm(q)
        z = sat(euler2(np.concatenate((baseError, jointError)), z, h), z_max)

        # Reference filters
        j = np.flatnonzero(t >= _T_S)[-1]
        pos_d = euler2((_POS_S[:, j] - pos_d) / T, pos_d, h)
        theta_d = euler2((_THETA_S[:, j] - theta_d) / T, theta_d, h)
        quat_e_f = quatprod(_conjugate(_QUAT_S[:, j]), quat_d)
        if hysteresis_mode_f * quat_e_f[0] <= -hysteresis_width_f:
            hysteresis_mode_f = -hysteresis_mode_f
        quat_d = euler2(
            -Tquat(quat_d) @ quat_e_f[1:] * hysteresis_mode_f / Tq, quat_d, h
        )
        quat_d = quat_d / np.linalg.norm(quat_d)
    return data


_VELOCITIES = ("Surge (m/s)", "Sway (m/s)", "Heave (m/s)")
_VELOCITIES += ("Roll rate (deg/s)", "Pitch rate (deg/s)", "Yaw rate (deg/s)")


def animateSIMeelume(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> FuncAnimation:
    """Replay the actual and desired robot of ``SIMeelume`` in 3-D.

    One frame is drawn every 2 s of simulated time, and the view follows the
    base. With ``basename``, the animation is saved as ``<basename>_anim.gif``.
    ``display`` shows it. Return the Matplotlib animation; keep a reference to
    it for as long as it is shown.
    """
    time, state = data["time"], data["state"]
    kc = eelume()
    idx = kc["index"]
    position = state[:, idx["position"]]
    actual = (position, state[:, idx["quaternion"]], state[:, idx["jointAngle"]])
    desired = (
        data["positionReference"],
        data["quaternionReference"],
        data["jointReference"],
    )
    step = 1 if time.size < 2 else max(1, round(2 / (time[1] - time[0])))
    samples = np.unique(np.append(np.arange(0, time.size, step), time.size - 1))

    def shape(motion: tuple, i: int) -> np.ndarray:
        """East, North and Down of the link origins and of the tip."""
        origins, rotations = eelumeLinkPoses(*(values[i] for values in motion), kc)
        tip = origins[:, -1] + rotations[-1][:, 0] * kc["l"][-1]
        return np.column_stack((origins, tip))[[1, 0, 2]]

    def setup(figure: Figure) -> Callable[[int], None]:
        axes = figure.add_subplot(projection="3d")
        (robot,) = axes.plot([], [], [], "o-", color=BLUE, lw=3, ms=4, label="Actual")
        (wanted,) = axes.plot([], [], [], "--", color=ORANGE, lw=2, label="Desired")
        axes.set(xlabel="East (m)", ylabel="North (m)", zlabel="Down (m)")
        legend(axes)
        axes.view_init(elev=30, azim=-115)  # view(-25, 30) of MATLAB
        axes.set_box_aspect((1, 1, 1))

        def draw(frame: int) -> None:
            i = samples[frame]
            robot.set_data_3d(*shape(actual, i))
            wanted.set_data_3d(*shape(desired, i))
            north, east, down = position[i]
            axes.set_xlim(east - 5, east + 5)
            axes.set_ylim(north - 5, north + 5)
            axes.set_zlim(down + 5, down - 5)  # Down points downwards
            axes.set_title(f"Eelume at {time[i]:.0f} / {time[-1]:.0f} s")

        return draw

    return replay(setup, samples.size, "Eelume link motion", (7, 7), basename, display)


def plotSIMeelume(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Plot the base motion, trajectory, orientation and joints of the robot."""
    t, state = data["time"], data["state"]
    kc = eelume()
    idx, n = kc["index"], kc["n_joints"]
    nu_b = state[:, :6].copy()
    nu_b[:, 3:] = np.rad2deg(nu_b[:, 3:])
    theta_dot = state[:, idx["jointRate"]]
    pos_b = state[:, idx["position"]]
    theta = state[:, idx["jointAngle"]]
    rows = (n + 1) // 2

    with figures(basename, display) as new:
        figure = new(1, "Eelume base velocity", (11, 9))
        for j, label in enumerate(_VELOCITIES):
            axes = panel(figure, 3, 2, j + 1, xlabel="Time (s)", ylabel=label)
            axes.plot(t, nu_b[:, j])
            if j == 2:  # w is positive downwards
                axes.invert_yaxis()

        figure = new(2, "Eelume joint rates", (11, 2.5 * rows + 1))
        for j in range(n):
            axes = panel(
                figure,
                rows,
                2,
                j + 1,
                xlabel="Time (s)",
                ylabel=f"Joint {j + 1} (rad/s)",
            )
            axes.plot(t, theta_dot[:, j])

        figure = new(3, "Eelume base position", (9, 9))
        for j, label in enumerate(("North (m)", "East (m)", "Down (m)")):
            axes = panel(figure, 3, 1, j + 1, xlabel="Time (s)", ylabel=label)
            axes.plot(t, pos_b[:, j], label="Actual")
            axes.plot(t, data["positionReference"][:, j], label="Desired")
        axes.invert_yaxis()  # the last panel is Down
        legend(axes)

        figure = new(4, "Eelume base trajectory", (8, 11))
        axes = panel(figure, 2, 1, 1, xlabel="East (m)", ylabel="North (m)")
        axes.plot(pos_b[:, 1], pos_b[:, 0])
        axes.set_aspect("equal", adjustable="datalim")
        axes = figure.add_subplot(2, 1, 2, projection="3d")
        axes.plot(pos_b[:, 1], pos_b[:, 0], pos_b[:, 2])
        axes.set(xlabel="East (m)", ylabel="North (m)", zlabel="Down (m)")
        axes.invert_zaxis()
        axes.view_init(elev=30, azim=-115)  # MATLAB view(-25, 30)

        # Euler angles for display; the dynamics use quaternions
        actual = np.array([q2euler(q) for q in state[:, idx["quaternion"]]])
        desired = np.array([q2euler(q) for q in data["quaternionReference"]])
        figure = new(5, "Eelume base orientation", (9, 9))
        for j, label in enumerate(("Roll (rad)", "Pitch (rad)", "Yaw (rad)")):
            axes = panel(figure, 3, 1, j + 1, xlabel="Time (s)", ylabel=label)
            axes.plot(t, actual[:, j], label="Actual")
            axes.plot(t, desired[:, j], label="Desired")
        legend(axes)

        figure = new(6, "Eelume joint angles", (11, 2.5 * rows + 1))
        for j in range(n):
            axes = panel(
                figure,
                rows,
                2,
                j + 1,
                xlabel="Time (s)",
                ylabel=f"Joint {j + 1} (rad)",
            )
            axes.plot(t, theta[:, j], label="Actual")
            axes.plot(t, data["jointReference"][:, j], label="Desired")
        legend(axes)
    return new.figures


if __name__ == "__main__":
    raise SystemExit(run_module(__name__))
