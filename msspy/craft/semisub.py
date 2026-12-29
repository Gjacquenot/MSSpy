"""Semisubmersible drilling rig ported from MSS ``CRAFT/SHIP/models/semisubModels``.

MATLAB documentation
--------------------
From ``CRAFT/SHIP/models/semisubModels/data_rig.m``:

DATA_RIG    Configuration program for computation of LF semi-sub. model
            Edit file by including main semi-sub. dimensions from drawing.
            Coordinates are in FSD axes from the original geometry origin
            at the pontoon baseline. The design waterline is at z = -draft.

            Inputs: main dimensions
            Output:  DATCONF   (array struct) used by rig.m

_________________________________________________________________

        L11      L12      L13
     |-------------------------|   Pi = pontoon i  (x)
  P1 |     O     x o        o  |   Lij = leg j pontoon i (o)
     |-------------------------|
                   |
                   |
    ---------------------------------------------> x
                   |
                   |
     |-------------------------|
  P2 |     o     x o        o  |
     |-------------------------|
         L21     L22       L23
                   |
                   |
                   v   y

Original author: 12 March 2000  Thor I. Fossen
________________________________________________________________
"""

from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from ..library.constants import mssConstants
from ..library.kinematics import Hmtrx

Array = NDArray[np.float64]

# Added mass coefficient against width/height ratio, and roll correction factor
_RATIO1 = [0, 0.5, 1.0, 2.0, 3.0, 4.0, 5.0]
_CM = [1, 1.32, 1.51, 1.69, 1.82, 1.91, 2.00]
_RATIO2 = [0, 0.125, 0.25, 0.375, 0.50, 0.625, 0.75, 0.875, 1.00]
_CR = [1.0, 1.20, 1.20, 1.20, 1.20, 1.20, 1.26, 1.47, 1.86]


class RigModel(NamedTuple):
    M: Array
    D: Array
    G: Array
    MRB: Array
    MA: Array
    r_bG: Array
    r_bB: Array
    T_z: float
    T_phi: float
    T_theta: float
    r_bW: Array


def rig(reference: str | None = None) -> RigModel:
    """System matrices of the rig about the geometry origin, or ``rig("CG")``.

    The plots, printout and ``rig.mat`` file of the MATLAB version are left out.

    MATLAB documentation
    --------------------
    From ``CRAFT/SHIP/models/semisubModels/rig.m``:

    [M,D,G,MRB,MA,r_bG,r_bB,T_z,T_phi,T_theta,r_bW] = rig
    Computes the 6-DOF parameters for the semisubmersible in data_rig.m.
    rig returns matrices at the original geometry origin, plots the model
    diagnostics and saves MA, MRB, D and G. rig('CG') returns the matrices
    at CG for SIMsemisub without plotting or saving a file.

    r_bG, r_bB and r_bW point from the matrix reference to CG, CB and
    midships on the design waterline, respectively, in FSD axes (m).
    T_z, T_phi and T_theta are the diagonal-mode period estimates.

    Original author: 2000-03-12 Thor I. Fossen
    """
    useCG = reference is not None
    if useCG and reference.upper() != "CG":
        raise ValueError("Use rig() for the geometry origin or rig('CG') for CG")

    constant = mssConstants()
    rho, g = constant.rho_water, constant.g
    T_draft = 23.6
    N_l = 4
    m = 27162500.0
    r_x, r_y, r_z = 30.0, 32.0, 37.0
    r_bG = np.array([-0.5, 0, -19.5])
    T_x, T_y, T_n = 100.0, 200.0, 80.0
    H_p, B_p, L_p, CB_p = 13.0, 12.0, 84.6, 0.75  # pontoons
    CB_l = 0.80  # legs
    B_l = np.full(N_l, 16.0)
    L_l = np.full(N_l, 12.0)
    leg_xy = np.array([[24.0, 21.0], [24.0, -21.0], [-24.0, -21.0], [-24.0, 21.0]])
    D_b, L_b = 1.7, 2 * 30
    R_b = np.array([0.0, 0, -12])

    R_p = np.array([[0, 21.0, -H_p / 2], [0, -21.0, -H_p / 2]])
    nabla_p = 2 * CB_p * (L_p * B_p * H_p)
    m_p = rho * nabla_p

    # Pontoons
    Cm22 = np.interp(min(B_p / H_p, 5.0), _RATIO1, _CM)
    A22_2D = Cm22 * rho * np.pi * (H_p / 2) ** 2
    Cm33 = np.interp(min(H_p / B_p, 5.0), _RATIO1, _CM)
    A33_2D = Cm33 * rho * np.pi * (B_p / 2) ** 2
    Cr = np.interp(min(H_p / B_p, 1.0), _RATIO2, _CR)

    A = np.diag(
        [
            0.10 * m_p,
            A22_2D * L_p,
            0.7 * A33_2D * L_p,
            (1 / 4) * Cr * np.pi * rho * L_p * (B_p / 2) ** 2,
            A33_2D * (2 / 3) * (L_p / 2) ** 3,
            A22_2D * (2 / 3) * (L_p / 2) ** 3,
        ]
    )
    A_p = sum(Hmtrx(r).T @ A @ Hmtrx(r) for r in R_p)

    # Legs (box shaped)
    H_l = T_draft - H_p
    nabla_l = np.sum(CB_l * B_l * H_l * L_l)
    R_l = np.column_stack((leg_xy, np.full(N_l, -(H_p + H_l / 2))))
    A_l = np.zeros((6, 6))
    for B_i, L_i, r_i in zip(B_l, L_l, R_l, strict=True):
        A22 = np.interp(B_i / L_i, _RATIO1, _CM) * rho * np.pi * (L_i / 2) ** 2
        A11 = np.interp(L_i / B_i, _RATIO1, _CM) * rho * np.pi * (B_i / 2) ** 2
        A = np.diag(
            [
                A11 * H_l,
                A22 * H_l,
                0,
                A11 * (2 / 3) * (H_l / 2) ** 3,
                A22 * (2 / 3) * (H_l / 2) ** 3,
                0,
            ]
        )
        A_l += Hmtrx(r_i).T @ A @ Hmtrx(r_i)

    # Brace
    nabla_b = L_b * np.pi * (D_b / 2) ** 2
    m_b = rho * nabla_b
    A_b = np.diag([1.0 * m_b, 1.0 * m_b, 0.1 * m_b, 0, 0, 0])
    A_b = Hmtrx(R_b).T @ A_b @ Hmtrx(R_b)

    nabla = nabla_p + nabla_l + nabla_b
    Ix, Iy, Iz = m * r_x**2, m * r_y**2, m * r_z**2

    # Water plane. The second moments follow the upstream expressions.
    Ao = CB_l * (B_l * L_l)
    Awp = np.sum(Ao)
    I_L = np.sum(Ao * (R_l[:, 0] ** 2 + (1 / 12) * L_l * B_l**3))
    I_T = np.sum(Ao * (R_l[:, 1] ** 2 + (1 / 12) * B_l * L_l**3))

    sum_l = np.sum(R_l * (Ao * H_l)[:, None], axis=0)
    sum_wp = np.sum(
        np.column_stack((leg_xy, np.full(N_l, -T_draft))) * Ao[:, None], axis=0
    )
    sum_p = 0.5 * nabla_p * (R_p[0] + R_p[1])
    r_bB = (sum_p + sum_l + nabla_b * R_b) / nabla
    rWP = sum_wp / Awp
    r_bW = np.array([0, 0, -T_draft])

    BG = r_bB[2] - r_bG[2]
    GM_L = I_L / nabla - BG
    GM_T = I_T / nabla - BG

    G_WP = np.diag(
        [0, 0, rho * g * Awp, rho * g * nabla * GM_T, rho * g * nabla * GM_L, 0]
    )
    G = Hmtrx(rWP).T @ G_WP @ Hmtrx(rWP)

    H = Hmtrx(r_bG)
    Hinv = Hmtrx(-r_bG)
    G_CG = Hinv.T @ G @ Hinv
    MA = A_p + A_l + A_b
    MA_CG = Hinv.T @ MA @ Hinv
    MRB_CG = np.diag([m, m, m, Ix, Iy, Iz])
    MRB = H.T @ MRB_CG @ H
    M = MA + MRB
    M_CG = MA_CG + MRB_CG

    # Linear damping from time constants and relative damping ratios
    v = 2 * np.sqrt(1 - 0.995**2)  # the same for heave, roll and pitch
    D_CG = np.diag(
        [
            M_CG[0, 0] / T_x,
            M_CG[1, 1] / T_y,
            v * np.sqrt(M_CG[2, 2] * G_CG[2, 2]),
            v * np.sqrt(M_CG[3, 3] * G_CG[3, 3]),
            v * np.sqrt(M_CG[4, 4] * G_CG[4, 4]),
            M_CG[5, 5] / T_n,
        ]
    )
    D = H.T @ D_CG @ H

    if useCG:
        M, D, G, MRB, MA = M_CG, D_CG, G_CG, MRB_CG, MA_CG
        r_bB = r_bB - r_bG
        r_bW = r_bW - r_bG
        r_bG = np.zeros(3)

    T_z, T_phi, T_theta = (
        2 * np.pi / np.sqrt((G[i, i] / M[i, i]) * (1 - (v / 2) ** 2)) for i in (2, 3, 4)
    )
    return RigModel(M, D, G, MRB, MA, r_bG, r_bB, T_z, T_phi, T_theta, r_bW)
