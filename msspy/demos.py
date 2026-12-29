"""The MSS demos (upstream: mssDemos).

Each demo returns the data that MATLAB plots, with angles in radians; the figures
of ``NameDemo`` are drawn by ``plotNameDemo``, in this module.
"""

from collections.abc import Mapping
from pathlib import Path

import numpy as np
from scipy.linalg import expm

from .examples.maneuvering import exPullout, exTurnCircle, exZigZag
from .library.kinematics import Tquat, euler2q, eulerang, q2euler
from .library.numerical_methods import euler2
from .library.plotting import BLUE, RED, Figure, figures, legend, panel
from .library.wave_spectra import waveSpectrum


def KinDemo() -> dict:
    """Euler-angle and quaternion kinematics for the same angular velocity.

    ``xdata`` holds [q, euler] from the Euler angles and ``qdata`` [q, euler]
    from the quaternion.

    MATLAB documentation
    --------------------
    From ``mssDemos/KinDemo.m``:

    KINDEMO   Demonstration of kinematic computations. Comparative study of
    Euler angles and unit quaternions.

    Original author: Thor I. Fossen
    Date:      14 Jun 2014
    Revisions: 07 May 2022 - changed to exact discretization of quaternions
    """
    h, N = 0.05, 200
    euler0 = np.deg2rad([10, 5, 1])
    nu = np.sin(np.arange(N + 1) * h)[:, None] * [0.5, 0.1, -0.2]

    x = euler0.copy()
    xdata = np.zeros((N, 7))
    for i in range(N):
        xdata[i] = np.concatenate((euler2q(*x), x))
        J2 = eulerang(*x)[2]
        x = euler2(J2 @ nu[i], x, h)

    q = euler2q(*euler0)
    qdata = np.zeros((N, 7))
    for i in range(N):
        qdata[i] = np.concatenate((q, q2euler(q)))
        q = expm(Tquat(nu[i]) * h) @ q  # exact discretization
        q = q / np.linalg.norm(q)
    return {"t": h * np.arange(N), "xdata": xdata, "qdata": qdata}


def ManDemo(demo: int) -> dict:
    """Run exTurnCircle (1), exZigZag (2) or exPullout (3).

    MATLAB documentation
    --------------------
    From ``mssDemos/ManDemo.m``:

    Maneuvering trials demonstrated by simulating m-file vessel models:
    Type: >> mssHelp for more information

      1)  Turning circle for the Mariner-class cargo vessel and a container ship
          (see mariner.m and container.m)
      2)  Zigzag maneuvers for the Mariner class vessel and a container ship
          (see mariner.m and container.m)
      3)  Pullout maneuver for the Mariner-class cargo vessel and the Esso
          Osaka tanker (see mariner.m and tanker.m)

      0)  Quit
    """
    demos = {1: exTurnCircle, 2: exZigZag, 3: exPullout}
    if demo not in demos:
        raise ValueError("demo must be 1, 2 or 3")
    return demos[demo]()


def StabDemo(maneuver: int, N: int = 6000) -> dict:
    """Stability of a ship after a yaw impulse at t = 100 s.

    ``maneuver`` 1 has no control (straight-line stability), 2 and 3 a PD heading
    controller that is critically damped or underdamped (directional stability),
    and 4 a PID controller (positional motion stability).

    MATLAB documentation
    --------------------
    From ``mssDemos/StabDemo.m``:

    STABDEMO     Straight-line, directional and positional motion stability
    Original author: Thor I. Fossen
    Date:        2001-07-08
    Revisions:
    """
    if maneuver not in (1, 2, 3, 4):
        raise ValueError("maneuver must be 1, 2, 3 or 4")
    h = 0.1
    K, T, uo = 0.185, 107.3, 5.0
    r = psi = x = y = delta = z = 0.0
    out = np.zeros((N + 1, 5))
    for i in range(N + 1):
        out[i] = r, psi, x, y, delta

        if maneuver == 1:
            delta = 0.0
        else:
            zeta = 0.1 if maneuver == 3 else 1.0
            wn = (7 if maneuver == 4 else 3) / T
            Kp = (T / K) * wn * wn
            Kd = (T / K) * (2 * zeta * wn + 1 / T)
            delta = -Kp * psi - Kd * r
            if maneuver == 4:
                delta -= Kp * wn / 10 * z
                z += h * psi

        w = 1 if i == 999 else 0  # impulse
        r += h * (-r + K * delta + w) / T
        psi += h * r
        x += h * uo * np.cos(psi)
        y += h * uo * np.sin(psi)
    names = ("r", "psi", "x", "y", "delta")
    data = {"t": h * np.arange(N + 1), **dict(zip(names, out.T, strict=True))}
    return data | {"maneuver": maneuver}


def WaveDemo() -> dict:
    """Modified Pierson-Moskowitz, JONSWAP and Torsethaugen spectra.

    MATLAB documentation
    --------------------
    From ``mssDemos/WaveDemo.m``:

    wavedemo: MSS wave spectrum demonstration.

    Original author: Thor I. Fossen
    Date:       2001-08-14
    Revisions:
    """
    Hs, wmax, To = 10, 3.0, 5.0
    wo = 2 * np.pi / To
    w = 0.025 * np.arange(round(wmax / 0.025) + 1)
    return {
        "w": w,
        "Hs": Hs,
        "To": To,
        "S1": waveSpectrum(3, [Hs, To], w),
        "S2": waveSpectrum(7, [Hs, wo, 3.3], w),
        "S3": waveSpectrum(7, [Hs, wo, 2.0], w),
        "S4": waveSpectrum(8, [Hs, wo], w),
    }


def plotKinDemo(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Plot the quaternion and Euler angle kinematics of ``KinDemo``."""
    t, qdata, xdata = data["t"], data["qdata"], data["xdata"]
    quaternion = (r"$\eta$", r"$\epsilon_1$", r"$\epsilon_2$", r"$\epsilon_3$")
    angles = (r"$\phi$", r"$\theta$", r"$\psi$")
    panels = (
        (qdata[:, :4], quaternion, "Unit quaternion q from ODE", None),
        (np.rad2deg(qdata[:, 4:7]), angles, r"$[\phi,\theta,\psi]$ = q2euler(q)",
         "deg"),
        (xdata[:, :4], quaternion, r"q = euler2q($\phi,\theta,\psi$)", None),
        (np.rad2deg(xdata[:, 4:7]), angles,
         r"Euler angles $\phi,\theta$ and $\psi$ from ODE", "deg"),
    )  # fmt: skip
    with figures(basename, display) as new:
        figure = new(1, "Kinematics demo", (11, 8))
        for index, (values, names, title, unit) in enumerate(panels):
            axes = panel(figure, 2, 2, index + 1, xlabel="Time (s)", title=title)
            if unit:
                axes.set_ylabel(unit)
            axes.plot(t, values, label=names)
            legend(axes)
    return new.figures


def plotStabDemo(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Plot the path, yaw rate and yaw angle of ``StabDemo``."""
    kind = (
        "Straight-line stability",
        "Directional stability (critically damped)",
        "Directional stability (underdamped)",
        "Positional motion stability",
    )[data["maneuver"] - 1]
    t, x = data["t"], data["x"]
    with figures(basename, display) as new:
        figure = new(1, "Stability demo", (10, 8))
        axes = panel(figure, 2, 2, (1, 2), title=f"XY-Plot: {kind}")
        axes.set(xlabel="x (m)", ylabel="y (m)")
        axes.plot(x, data["y"], color=BLUE)
        axes.plot(x, np.zeros(x.size), color=RED)
        for index, (values, title) in enumerate(
            ((data["r"], "r (deg/s)"), (data["psi"], r"$\psi$ (deg)")), 3
        ):
            axes = panel(figure, 2, 2, index, xlabel="Time (s)", title=title)
            axes.plot(t, np.rad2deg(values))
    return new.figures


def plotWaveDemo(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Plot the normalised wave spectra of ``WaveDemo``."""
    w, scale = data["w"], data["To"] * data["Hs"] ** 2
    with figures(basename, display) as new:
        figure = new(1, "Wave spectrum demo", (10, 6))
        axes = panel(
            figure,
            1,
            1,
            1,
            xlabel=r"$\omega$ (rad/s)",
            title=r"$S(\omega)/(H_s^2 T_0)$",
        )
        for key, style, marker, label in (
            ("S1", "-", "*", "Modified Pierson-Moskowitz"),
            ("S2", "-", None, r"JONSWAP for $\gamma$ = 3.3"),
            ("S3", "-.", None, r"JONSWAP for $\gamma$ = 2.0"),
            ("S4", "-", "o", "Torsethaugen"),
        ):
            axes.plot(w, data[key] / scale, style, marker=marker, label=label)
        legend(axes)
    return new.figures
