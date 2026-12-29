"""Hydrostatics and load-condition examples of ``mssExamples``."""

from collections.abc import Mapping
from pathlib import Path

import numpy as np

from ..hydro.vessels import hydrodynamicReference, loadVessel
from ..library.constants import mssConstants
from ..library.kinematics import Hmtrx
from ..library.modeling import GM_surfaced2submerged, Gmtrx, gvect, spheroid
from ..library.periods import vesselPeriods
from ..library.plotting import AQUA, BLACK, BLUE, GREEN, RED, Figure, figures, panel


def exAUVHydrostatics(phi: float, theta: float) -> dict:
    """Restoring forces of a spheroidal AUV at roll ``phi`` and pitch ``theta``.

    MATLAB prompts for the two angles.

    MATLAB documentation
    --------------------
    From ``mssExamples/exAUVHydrostatics.m``:

    exAUVhydrostatics calculates various AUV parameters including dimensions,
    physical properties, center of gravity (CG), center of buoyancy (CB),
    moments of inertia, metacentric heights, and the g vector based on
    Fossen (2027, Chapter 4.1).

    References:
         T. I. Fossen (2027). Handbook of Marine Craft Hydrodynamics and
              Motion Control. 3rd Edition, Wiley. URL: www.fossen.biz/wiley

    Original author: Thor I. Fossen
    Date:      2024-07-22
    Revisions:
    """
    L_auv, D_auv = 1.6, 0.19
    constant = mssConstants()
    rho, g = constant.rho_water, constant.g
    r_bG, r_bB = np.array([0, 0, 0.02]), np.zeros(3)

    MRB = spheroid(L_auv / 2, D_auv / 2, np.zeros(3), r_bG)[0]
    m = MRB[0, 0]
    nabla = m / rho
    W = m * g
    B = W  # neutrally buoyant
    return {
        "m": m,
        "nabla": nabla,
        "W": W,
        "B": B,
        "gVect": gvect(W, B, theta, phi, r_bG, r_bB),
    }


def exShipHydrostatics() -> dict:
    """Metacentric heights and restoring matrix of a ship from its dimensions.

    MATLAB documentation
    --------------------
    From ``mssExamples/exShipHydrostatics.m``:

    This script calculates various ship parameters including dimensions,
    physical properties, center of gravity (CG), center of buoyancy (CB),
    moments of inertia, metacentric heights, and the G matrix based on
    Fossen (2027, Chapter 4.2).

    References:
         T. I. Fossen (2027). Handbook of Marine Craft Hydrodynamics and
              Motion Control. 3rd. Edition, Wiley. URL: www.fossen.biz/wiley

    Original author: Thor I. Fossen
    Date:      2024-07-22
    Revisions:
    """
    L, B, T = 92.0, 21.0, 6.0
    rho = mssConstants().rho_water
    Cb = 0.75
    nabla = Cb * L * B * T
    m = rho * nabla
    r_bG = np.array([-0.5, 0, -1])
    Cw = 0.85
    Awp = Cw * B * L

    KB = (1 / 3) * (5 * T / 2 - nabla / Awp)  # Morrish
    k_munro_smith = (6 * Cw**3) / ((1 + Cw) * (1 + 2 * Cw))
    r_bB = np.array([-0.5, 0, T - KB])
    BG = r_bB[2] - r_bG[2]
    GM_T = k_munro_smith * (B**3 * L) / 12 / nabla - BG
    GM_L = 0.7 * (L**3 * B) / 12 / nabla - BG

    LCF = -0.5
    G = Gmtrx(nabla, Awp, GM_T, GM_L, LCF, np.zeros(3))
    return {
        "m": m,
        "nabla": nabla,
        "r_bB": r_bB,
        "GM_T": GM_T,
        "GM_L": GM_L,
        "G": G,
    }


def exBoxShapedShip() -> dict:
    """Metacentric height, heave and roll periods of a box-shaped ship.

    MATLAB documentation
    --------------------
    From ``mssExamples/exBoxShapedShip.m``:

    This script computes the transverse metacentric height GM_T, and the
    heave and roll periods of a box-shaped ship with the coordinate origin (CO)
    at midships on the centerline using the hydrostatic formulas by Fossen
    (2027, Chapter 4.2).

    References:
     T. I. Fossen (2027). Handbook of Marine Craft Hydrodynamics and
         Motion Control. 3rd Edition, Wiley. URL: www.fossen.biz/wiley

    Original author: Thor I. Fossen
    Date:      2024-07-22
    Revisions:
    """
    constant = mssConstants()
    rho, g = constant.rho_water, constant.g
    L, B, T = 80.0, 20.0, 6.0
    R44 = 0.35 * B
    zB, zG = T / 2, -2.0
    nabla = L * B * T
    m = rho * nabla

    BM_T = (1 / 12) * B**3 * L / nabla
    GM_T = BM_T - (zB - zG)
    Ix_CF = m * R44**2 + m * zG**2
    A44_CF = 0.2 * Ix_CF
    T3 = 2 * np.pi * np.sqrt(2 * T / g)
    T4 = 2 * np.pi * np.sqrt((Ix_CF + A44_CF) / (rho * g * nabla * GM_T))
    return {"m": m, "nabla": nabla, "GM_T": GM_T, "T3": T3, "T4": T4}


def exLoadCondition(vessel: Mapping | None = None) -> dict:
    """Natural periods of a vessel and how they vary with draft and GM.

    MATLAB documentation
    --------------------
    From ``mssExamples/exLoadCondition.m``:

    exLoadCondition plots heave, roll, and pitch periods versus loading parameters.
    Roll and pitch periods are plotted against GM_T and GM_L, respectively;
    the heave period is plotted against draft T. The undamped, decoupled
    estimates use the center of flotation (CF), as in Chapter 4.

    Example calls:
      exLoadCondition          % Use the bundled supply vessel
      exLoadCondition(vessel)  % Use an MSS surface-vessel structure

    Original author: Thor I. Fossen
    Date:      2005-09-26
    Revisions:
      2019-04-25: Extended to include heave, roll, and pitch.
      2026-10-27: Use vesselPeriods; move loadcond to exLoadCondition.
      2026-10-27: Load the default supply MAT-file from the MATLAB path.
      2026-12-21: Use undamped natural frequencies and refer coefficients to CF.
    """
    vessel = loadVessel("supply.mat") if vessel is None else vessel
    main = vessel["main"]
    T, g = main["T"], main["g"]
    C = np.asarray(vessel["C"], dtype=float)
    G = C[:, :, -1] if C.ndim == 3 else C[:, :, -1, 0]
    if hydrodynamicReference(vessel)[0] == "CG":
        r_CF_ref = np.ravel(main["CG"]) - np.ravel(main["CF"])
    else:
        r_CF_ref = np.array([G[2, 4], -G[2, 3], 0]) / G[2, 2]

    H = Hmtrx(r_CF_ref)
    MRB = H.T @ np.asarray(vessel["MRB"], dtype=float) @ H
    G = H.T @ G @ H
    A, B = (np.array(vessel[name], dtype=float) for name in ("A", "B"))
    if A.ndim == 4:
        A, B = A[..., 0], B[..., 0]
    for k in range(np.size(vessel["freqs"])):
        A[:, :, k] = H.T @ A[:, :, k] @ H
        B[:, :, k] = H.T @ B[:, :, k] @ H

    omega_n = vesselPeriods(vessel["freqs"], MRB, A, B, G)[3]
    T3, T4, T5 = 2 * np.pi / omega_n
    M44 = G[3, 3] / omega_n[1] ** 2
    M55 = G[4, 4] / omega_n[2] ** 2
    W = main["rho"] * g * main["nabla"]
    GM_T, GM_L = G[3, 3] / W, G[4, 4] / W

    T_draft = 0.01 + 0.1 * np.arange(int(np.floor((1.5 * T - 0.01) / 0.1 + 1e-9)) + 1)
    GMT = np.linspace(min(1, GM_T / 2), 1.2 * GM_T, 100)
    GML = np.linspace(min(10, GM_L / 2), 1.2 * GM_L, 100)
    return {
        "T": T,
        "T3": T3,
        "T4": T4,
        "T5": T5,
        "GM_T": GM_T,
        "GM_L": GM_L,
        "kappa_roll": M44 / MRB[3, 3] - 1,
        "kappa_pitch": M55 / MRB[4, 4] - 1,
        "T_draft": T_draft,
        "T_heave": 2 * np.pi * np.sqrt(2 * T_draft / g),
        "GMT": GMT,
        "T_roll": 2 * np.pi * np.sqrt(M44 / (W * GMT)),
        "GML": GML,
        "T_pitch": 2 * np.pi * np.sqrt(M55 / (W * GML)),
    }


def exPlotGM(targetDepth: float = 10) -> dict:
    """GM of a vessel going from surfaced to submerged.

    MATLAB documentation
    --------------------
    From ``mssExamples/exPlotGM.m``:

    exPlotGM
    Example script to compute and plot hydrostatic stability parameters (GM, BM)
    and center of buoyancy zB for an underwater vehicle transitioning from
    surfaced to fully submerged conditions.

    [GM_T, BM_T, zB] = GM_surfaced2submerged(I_T, nabla, zn, T, zB_surface, ...
       zB_submerged, zG) computes the transverse stability parameters.

    Original author: Thor I. Fossen
    Date:      2024-11-08
    Revisions:
    """
    L, B, T = 4.0, 2.0, 2.0
    nabla = 0.6 * L * B * T
    I_T = 1 / 12 * B**3 * L
    zB_surface, zB_submerged = T / 3, T / 2
    zG = T / 2 + 0.3

    zn = 0.2 * np.arange(int(np.floor(targetDepth / 0.2 + 1e-9)) + 1)
    GM_T, BM_T, zB = np.array(
        [
            GM_surfaced2submerged(I_T, nabla, z, T, zB_surface, zB_submerged, zG)
            for z in zn
        ]
    ).T
    return {
        "zn": zn,
        "BG": -(zG - zB),
        "GM_T": GM_T,
        "BM_T": BM_T,
        "zB": zB,
        "zG": np.full(zn.size, zG),
    }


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
