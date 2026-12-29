"""Modeling functions ported from MSS ``LIBRARY/modeling``.

Upstream plotting options are not ported.
"""

from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..gnc.utils import rangeCheck
from ..hydro.drag import Hoerner, cylinderDrag
from . import wageningen_data as wag
from .constants import mssConstants
from .kinematics import Hmtrx, Smtrx

Array = NDArray[np.float64]


def _vector(a: ArrayLike) -> Array:
    return np.asarray(a, dtype=float).ravel()


# --- Rigid body and added mass -----------------------------------------------


def m2c(M: ArrayLike, nu: ArrayLike) -> Array:
    """Coriolis-centripetal matrix C(nu) of the inertia matrix ``M`` (3 or 6 DOF).

    MATLAB documentation
    --------------------
    From ``LIBRARY/modeling/m2c.m``:

    C = m2c(M,nu) computes the Coriolis-centripetal matrix C(nu) from the
    the system inertia matrix M > 0 for varying velocity nu.
    If M is a 6x6 matrix and nu = [u, v, w, p, q, r]', the output is a 6x6 C matrix
    If M is a 3x3 matrix and nu = [u, v, r]', the output is a 3x3 C matrix.

    Examples: CRB = m2c(MRB, nu)
              CA  = m2c(MA, nu)
    Output:
     C:  Coriolis-centripetal matrix C = C(nu)

    Inputs:
     M:  6x6 or 3x3 rigid-body MRB or added mass MA system matrix
     nu: nu = [u, v, w, p, q, r]' or nu = [u, v, r]'

    The Coriolis and centripetal matrix depends on nu1 = [u,v,w]' and nu2 =
    [p,q,r]' as shown in Fossen (2027, Theorem 3.2). Alternatively, the matrix
    CRB = CRB(nu2) can be computed using

    [MRB, CRB] = rbody(m, R44, R55, R66, nu2, r_bP)

    which only requires the angular velocity vector nu2 = [p, q, r]'. This is
    known as the linear velocity-independent representation.

    Original author: Thor I. Fossen
    Date:      2001-06-14
    Revisions: 2002-06-26  M21 = M12 is corrected to M12'.
               2004-01-10  The computation of C(nu) is generalized to a
                           nonsymmetric M > 0 (experimental data).
               2020-10-22  Generalized to accept 3-DOF horizontal-plane models.
               2021-04-24  Updated the documentation.
               2026-10-07  Corrected the 3-DOF formulation to use the full
                           momenta (E. Krizman)
    """
    M = np.asarray(M, dtype=float)
    M = 0.5 * (M + M.T)
    nu = _vector(nu)
    if nu.size == 6:
        nu1_dot = M[:3, :3] @ nu[:3] + M[:3, 3:] @ nu[3:]
        nu2_dot = M[:3, 3:].T @ nu[:3] + M[3:, 3:] @ nu[3:]
        return np.block(
            [
                [np.zeros((3, 3)), -Smtrx(nu1_dot)],
                [-Smtrx(nu1_dot), -Smtrx(nu2_dot)],
            ]
        )
    p = M @ nu
    return np.array([[0, 0, -p[1]], [0, 0, p[0]], [p[1], -p[0], 0]])


def _rigid_body(
    m: float, inertia: Array, nu2: ArrayLike, r_bG: ArrayLike
) -> tuple[Array, Array]:
    """Move the CG mass and Coriolis matrices to the point ``r_bG`` refers to."""
    zero = np.zeros((3, 3))
    MRB_CG = np.block([[m * np.eye(3), zero], [zero, inertia]])
    CRB_CG = np.block([[m * Smtrx(nu2), zero], [zero, -Smtrx(inertia @ _vector(nu2))]])
    H = Hmtrx(r_bG)
    return H.T @ MRB_CG @ H, H.T @ CRB_CG @ H


def rbody(
    m: float,
    R44: float,
    R55: float,
    R66: float,
    nu2: ArrayLike,
    r_bG: ArrayLike,
) -> tuple[Array, Array]:
    """Return ``(MRB, CRB)`` from mass, radii of gyration and CG position.

    MATLAB documentation
    --------------------
    From ``LIBRARY/modeling/rbody.m``:

    [MRB,CRB] = rbody(m,R44,R55,R66,nu2,r_bG) computes the 6x6 rigid-body
    mass and Coriolis-centripetal matrices expressed at the body-fixed origin CO.
    If r_bG = [0 0 0]', the center of gravity (CG) coincides with CO and the
    matrices are computed about CO = CG.

    In general nu = [u, v, w, p, q, r]' but for a rigid body there exists a
    parametrization CRB = CRB(nu2) which is independent of the linear velocity
    nu1 = [u, v, w]'. This is particularly useful for relative equations of
    motion with irrotational current velocity nu_c = [u_c, v_c, w_c, 0, 0, 0]':

      MRB*nudot + CRB(nu2)*nu = MRB*nudot_r + CRB(nu2_r)*nu_r = tau

    where nu_r = nu - nu_c and nu2_r is the angular part of nu_r.

    Outputs:
     MRB            - Rigid-body mass matrix about CO
     CRB = CRB(nu2) - Coriolis-centripetal matrix about CO (independent of nu1)

    Inputs:
     m              - Mass
     R44,R55,R66    - Radii of gyration about the CG
     nu2 = [p,q,r]' - Angular velocity vector
     r_bG           - Lever arm from CO to CG, expressed in {b}

    Original author: Thor I. Fossen
    Date:      2019-04-19
    Revisions:
     2021-04-21 - Improved the documentation
    """
    inertia = m * np.diag([R44**2, R55**2, R66**2])
    return _rigid_body(m, inertia, nu2, r_bG)


def _spheroid_inertia(a: float, b: float) -> tuple[float, float, float]:
    """Mass and moments of inertia of a water-filled prolate spheroid."""
    m = 4 / 3 * np.pi * mssConstants().rho_water * a * b**2
    return m, (2 / 5) * m * b**2, (1 / 5) * m * (a**2 + b**2)


def spheroid(
    a: float, b: float, nu2: ArrayLike, r_bG: ArrayLike
) -> tuple[Array, Array]:
    """Return ``(MRB, CRB)`` of a prolate spheroid with semi-axes ``a`` > ``b``.

    MATLAB documentation
    --------------------
    From ``LIBRARY/modeling/spheroid.m``:

    [MRB,CRB] = spheroid(a,b,nu2,r_bG) computes the 6x6 rigid-body mass
    and Coriolis-centripetal matrices of a prolate spheroid of length
    L = 2 * a and diameter D = 2 * b. The spheroid can be used to approximate
    a cylinder-shaped autonomous underwater vehicle (AUV). In general
    nu = [u, v, w, p, q, r]', while linear and angular velocities are denoted by
    nu1 = [u, v, w]' and nu2 = [p, q, r]'. The CRB matrix is computed using
    the linear velocity-independent representation (Fossen 2027, Chapter 3.3.2)
    according to:

     [MRB,CRB] = spheroid(a,b,[p, q, r]',[xG, yG, zG]')

    This is particular useful for the relative equations of motion where
    nu_r = nu - nu_c and nu_c = [u_c, v_c, w_c, 0, 0, 0]' is the irrotational
    current velocity. This implies that the AUV equations of motion about the CO
    satisfies:

     MRB * nudot + CRB(nu) * nu = MRB * nudot_r + CRB(nu_r) * nu_r = tau

    Outputs:
     MRB:                 Rigid-body mass matrix
     CRB = CRB(nu2):      Coriolis-centripetal matrix, independent of nu1

    Inputs:
     a, b:                Semiaxes a > b
     nu2 = [p, q, r]':    Angular velocity vector
     r_bG:               r_bG = [xG, yG, zG]' vector from CO to CG

    Original author: Thor I. Fossen
    Date:      24 April 2021
    """
    m, Ix, Iy = _spheroid_inertia(a, b)
    return _rigid_body(m, np.diag([Ix, Iy, Iy]), nu2, r_bG)


def imlay61(a: float, b: float, nu: ArrayLike, r44: float = 0.0) -> tuple[Array, Array]:
    """Return ``(MA, CA)``: added mass of a prolate spheroid (Imlay 1961).

    MATLAB documentation
    --------------------
    From ``LIBRARY/modeling/imlay61.m``:

    [MA,CA] = imlay61(a,b,nu,r44) computes the 6x6 hydrodynamic added mass
    system matrix MA and the 6x6 added mass Coriolis and centripetal matrix
    CA for a prolate spheroid with semiaxes a > b using the Lamb's
    k-factors k1, k2 and k_prime (Fossen 2027, Section 8.4.2). The matrix MA
    is assumed to  be diagonal when the CO is chosen on the centerline
    midtships. The length of the AUV is L = 2*a while the diameter is D = 2*b.

    Inputs: a, b: spheroid semiaxes a > b
            nu = [u, v, w, p, q, r]': generalized velocity vector
            r44: hydrodynamic added moment MA(4,4) = r44 * Ix in roll.
                 If r44 is not specified, MA(4,4) = 0.
                 Typical values for r44 are 0.2-0.4.

    Output: MA: 6x6 diagonal hydrodynamic added mass system matrix
            CA: 6x6 hydrodynamic added Coriolis and centripetal matrix

    Example: [MA,CA] = imlay61(a, b, [u,v,w,p,q,r]')
             [MA,CA] = imlay61(a, b, [u,v,w,p,q,r]', r44)

    Refs: Lamb, H. (1932). Hydrodynamics. Cambridge University Press. London.
          Imlay, F. H. (1961). The Complete Expressions for Added Mass of a
             Rigid Body Moving in an Ideal Fluid. Technical Report DTMB 1528.
             David Taylor Model Basin. Washington D.C.

    Original author: Thor I. Fossen
    Date:       24 Apr 2021
    Revisions:
    """
    if a < 0 or b < 0 or a <= b:
        raise ValueError("The semi-axes must satisfy a > b >= 0")
    m, Ix, Iy = _spheroid_inertia(a, b)
    e = np.sqrt(1 - (b / a) ** 2)
    log_ratio = np.log((1 + e) / (1 - e))
    alpha_0 = (2 * (1 - e**2) / e**3) * (0.5 * log_ratio - e)
    beta_0 = 1 / e**2 - (1 - e**2) / (2 * e**3) * log_ratio
    k1 = alpha_0 / (2 - alpha_0)
    k2 = beta_0 / (2 - beta_0)
    k_prime = (
        e**4
        * (beta_0 - alpha_0)
        / ((2 - e**2) * (2 * e**2 - (2 - e**2) * (beta_0 - alpha_0)))
    )
    MA = np.diag([m * k1, m * k2, m * k2, r44 * Ix, k_prime * Iy, k_prime * Iy])
    return MA, m2c(MA, nu)


def addedMassSurge(m: float, L: float, rho: float | None = None) -> tuple[float, float]:
    """Return ``(A11, A11 / m)``: approximate added mass in surge.

    MATLAB documentation
    --------------------
    From ``LIBRARY/modeling/addedMassSurge.m``:

    The function A11 = addedMassSurge(m,L,rho) approximates the added mass
    in surge by the formula of Söding (1982):

      A11 = -Xudot = 2.7 * rho * nabla^(5/3) / L^2

    Inputs:
      m:     mass of the ship or vehicle (kg)
      L:     length of the ship or vehicle (m)
      rho:   density of water (kg/m3), default value is 1025 kg/m3

    Outputs:
      A11:   added mass in surge (kg)
      ratio: optional output, ratio of added mass to actual mass (A11/m)

    Example usage:
      A11 = addedMassSurge(m, L)         - use default rho = 1025 (kg/m3)
      A11 = addedMassSurge(m, L, rho)
      [A11,ratio] = addedMassSurge(m, L, rho)

    Reference: H. Söding (1982). Prediction of Ship Steering Capabilities.
      Schiffstechnik, 3-29.

    Original author: Thor I. Fossen
    Date:      2021-12-17
    Revisions:
    """
    if rho is None:
        rho = mssConstants().rho_water
    nabla = m / rho
    A11 = 2.7 * rho * nabla ** (5 / 3) / L**2
    return A11, A11 / m


# --- Restoring forces and damping --------------------------------------------


def Gmtrx(
    nabla: float, A_wp: float, GMT: float, GML: float, x_F: float, r_bP: ArrayLike
) -> Array:
    """6x6 restoring matrix of a surface craft, referred to the point ``r_bP``.

    MATLAB documentation
    --------------------
    From ``LIBRARY/modeling/Gmtrx.m``:

    G = Gmtrx(nabla,A_wp,GMT,GML,x_F,r_bP) computes the 6x6 system spring
    stiffness matrix G about an arbitrarily point P for a floating vessel
    (small roll and pitch angles). For submerged vessels, use gvect.m or
    gRvect.m.

    Inputs:
     nabla: Volume displacement [m^3]
     Awp: Waterplane area [m^2]
     GMT, GML: Transverse/longitudinal metacentric heights [m]
     x_F: Signed longitudinal offset from CO to CF, positive forward [m].
          If LCF is measured forward from AP and CO is at midships,
          x_F = LCF - Lpp/2. Pass this offset, not the AP-based LCF.
     r_bP: Position vector from CO to P, expressed in body axes [m].
           Use zeros(3,1) for P = CO.

    Original author: Thor I. Fossen
    Date:       14 Jun 2001
    Revisions:  26 Jun 2002 variable Awp was replaced by A_wp, one zero
                            in G was removed (bugfix)
                20 Oct 2008 updated the documentation, start using r_p for an
                            arbitrarily point
                25 Apr 2019 added LCF as input parameter
                16 Dec 2021 minor updates of the documentation
                29 Oct 2026 corrected CO-to-P shift and clarified x_F
    """
    constant = mssConstants()
    weight = constant.rho_water * constant.g
    G_CF = np.diag([0, 0, weight * A_wp, weight * nabla * GMT, weight * nabla * GML, 0])
    H_F = Hmtrx([x_F, 0, 0])
    G_CO = H_F.T @ G_CF @ H_F
    H_P = Hmtrx(-_vector(r_bP))
    return H_P.T @ G_CO @ H_P


def _restoring(
    W: float,
    B: float,
    r_bG: ArrayLike,
    r_bB: ArrayLike,
    k1: float,
    k2: float,
    k3: float,
) -> Array:
    """Restoring vector from the last row (k1, k2, k3) of the rotation matrix."""
    r_bG = _vector(r_bG)
    r_bB = _vector(r_bB)
    x, y, z = r_bG * W - r_bB * B
    return np.array(
        [
            -(W - B) * k1,
            -(W - B) * k2,
            -(W - B) * k3,
            -y * k3 + z * k2,
            -z * k1 + x * k3,
            -x * k2 + y * k1,
        ]
    )


def gvect(
    W: float, B: float, theta: float, phi: float, r_bG: ArrayLike, r_bB: ArrayLike
) -> Array:
    """Restoring forces of a submerged body from Euler angles (note theta first).

    MATLAB documentation
    --------------------
    From ``LIBRARY/modeling/gvect.m``:

    g = gvect(W,B,theta,phi,r_bB,r_bB) computes the 6x1 vector of restoring
    forces about an arbitrarily point CO for a submerged body. Use
    g = gRvect(W,B,R,r_bG,r_bB) if the rotation matrix R is the desired input.
    For floating vessels, use Gmtrx.m.

    Inputs:
     W, B: weight and buoyancy (N)
     phi,theta: roll and pitch angles (rad)
     r_bG = [xG yG zG]: location of the CG with respect to the CO (m)
     r_bB = [xB yB zB]: location of the CB with respect to th CO (m)

    Original author: Thor I. Fossen
    Date:      14 Jun 2001
    Revisions: 20 Oct 2008 new description
               22 Sep 2013 corrected sign error on last row (Mohammad Khani)
               16 Dec 2021 minor updates of the documentation
    """
    cth = np.cos(theta)
    return _restoring(
        W, B, r_bG, r_bB, -np.sin(theta), cth * np.sin(phi), cth * np.cos(phi)
    )


def gRvect(W: float, B: float, R: ArrayLike, r_bG: ArrayLike, r_bB: ArrayLike) -> Array:
    """Restoring forces of a submerged body from the rotation matrix ``R``.

    MATLAB documentation
    --------------------
    From ``LIBRARY/modeling/gRvect.m``:

    g = gRvect(W,B,R,r_bG,r_bB) computes the 6x1 vector of restoring
    forces about an arbitrarily point CO for a submerged body using the
    rotation matrix R as input. Use g = gvect(W,B,theta,phi,r_bG,r_bB) for
    Euler angle inputs. For floating vessels, use Gmtrx.m. The following
    examples show how to use gvect.m and gRvect.m.

    Euler angles:
     R = Rzyx(phi,theta,psi)
     g = gRvect(W,B,R,r_bG,r_bB)            input: rotation matrix R
     g = gvect(W,B,theta,phi,r_bG,r_bB)     input: Euler angles phi, theta
    Unit quaternions:
     Rq = Rquat(q)
     g = gRvect(W,B,Rq,r_bG,r_bB)           input: rotation matrix Rq

    Inputs:
     W, B: weight and buoyancy (kg)
     R: rotation matrix Rzyx (Euler angles) or Rquat (unit quaternions)
     r_bG = [xG yG zG]: location of the CG with respect to the CO (m)
     r_bB = [xB yB zB]: location of the CB with respect to th CO (m)

    Original author: Thor I. Fossen
    Date:      16 Dec 2021
    Revisions:
    """
    R = np.asarray(R, dtype=float)
    return _restoring(W, B, r_bG, r_bB, *R[2])


def Dmtrx(
    T_126: ArrayLike,
    zeta_45: ArrayLike,
    MRB: ArrayLike,
    MA: ArrayLike,
    hydrostatics: ArrayLike,
) -> Array:
    """6x6 linear damping matrix from time constants and damping ratios.

    ``hydrostatics`` is ``[W, *r_bG, *r_bB]`` for a submerged vehicle, or the
    6x6 restoring matrix G for a surface craft.

    MATLAB documentation
    --------------------
    From ``LIBRARY/modeling/Dmtrx.m``:

    D = Dmtrx([T1, T2, T6],[zeta4,zeta5],MRB,MA,hydrostatics)
    computes the 6x6 linear damping matrix for marine craft (submerged and
    floating) by specifying the time constants [T1, T2, T6] in DOFs 1, 2 and 6.
    The time constants can be found by open-loop step responses. For roll and
    pitch the relative damping ratios are specified using [zeta4, zeta5].
    For floating vessels it is assumed that zeta3 = 0.2 in heave, while
    submerged vehicles are assumed to be neutrally buoyant, W = B, with equal
    time constants in heave and sway, that is T3 = T2.

    Inputs: T_126 = [T1, T2, T6]: time constants for DOFs 1, 2 and 6
            zeta_45 = [zeta4, zeta5]: relative damping ratios in DOFs 4 and 5
            MRB: 6x6 rigid-body system matrix (see rbody.m)
            MA:  6x6 hydrodynamic added mass system matrix
            hydrostatics = G for surface craft (see Gmtrx.m)
            hydrostatics = [W r_bg' r_bb'] for neutrally buoyant submerged
              vehicles where W = m*g, r_bg = [xg,yg,zg]' and r_bb = [xb,yb,zb]'

    Output: D: 6x6 diagonal linear damping matrix

    Examples:
     supply: D = Dmtrx([10 50 20], [0.2, 0.3], MRB, MA, G)
     tanker: D = Dmtrx([20 100 50], [0.2, 0.3], MRB, MA, G)
     AUV:    D = Dmtrx([5 10 10], [0.2, 0.3], MRB, MA,[m*g, [0,0,zg], [0,0,0])

    Original author: Thor I. Fossen
    Date:       24 Apr 2021
    Revisions:
    """
    M = np.asarray(MRB, dtype=float) + np.asarray(MA, dtype=float)
    T1, T2, T6 = _vector(T_126)
    zeta4, zeta5 = _vector(zeta_45)
    hydrostatics = np.asarray(hydrostatics, dtype=float)

    if hydrostatics.ndim == 1:
        W = hydrostatics[0]
        BG = hydrostatics[3] - hydrostatics[6]  # r_bG[z] - r_bB[z]
        w4 = np.sqrt(W * BG / M[3, 3])
        w5 = np.sqrt(W * BG / M[4, 4])
        heave = M[2, 2] / T2  # same time constant in sway and heave
    else:
        w3 = np.sqrt(hydrostatics[2, 2] / M[2, 2])
        w4 = np.sqrt(hydrostatics[3, 3] / M[3, 3])
        w5 = np.sqrt(hydrostatics[4, 4] / M[4, 4])
        heave = M[2, 2] * 2 * 0.2 * w3  # heave damping ratio 0.2 for ships

    return np.diag(
        [
            M[0, 0] / T1,
            M[1, 1] / T2,
            heave,
            M[3, 3] * 2 * zeta4 * w4,
            M[4, 4] * 2 * zeta5 * w5,
            M[5, 5] / T6,
        ]
    )


def modalFromMDG(M: ArrayLike, D: ArrayLike, G: ArrayLike) -> tuple[float, ...]:
    r"""Modal properties of M nu_dot + D nu + G eta = 0.

    Return ``(T1, T2, T6, w3, w4, w5, zeta3, zeta4, zeta5, T3)``; entries
    without a matching mode are NaN.

    MATLAB documentation
    --------------------
    From ``LIBRARY/modeling/modalFromMDG.m``:

    [T1,T2,T6,w3,w4,w5,zeta3,zeta4,zeta5] = modalFromMDG(M,D,G)
    [T1,T2,T6,w3,w4,w5,zeta3,zeta4,zeta5] = modalFromMDG(M,D,G,printFlag)
    [T1,T2,T6,w3,w4,w5,zeta3,zeta4,zeta5,T3] = modalFromMDG(M,D,G,printFlag)

    Compute modal properties of a linear 6-DOF vessel model:

        eta_dot = nu
        M * nu_dot + D * nu + G * eta = 0

    where
      M : 6x6 inertia + added mass matrix
      D : 6x6 linear damping matrix
      G : 6x6 hydrostatic restoring stiffness matrix

    The method forms the state-space system

        x = [eta; nu],   xdot = A * x
        A = [  0    I ;
              -M\G -M\D ]

    and computes the eigenvalues/vectors of A.

    Mapping of eigenmodes:
      • Real negative poles  → surge (DOF 1), sway (DOF 2), yaw (DOF 6),
          and heave (DOF 3) for a submerged vehicle with G(3,3) = 0
          - Identified as aperiodic modes with decay constants.
          - Time constants Ti = -1/p_real.

      • Complex conjugate poles → heave (DOF 3) for a floating vessel,
          roll (DOF 4), and pitch (DOF 5)
          - Identified as oscillatory modes.
          - Natural frequencies:  wi = sqrt(sigma² + ωd²)   [rad/s]
          - Damping ratios:       ζi = -sigma / wi          [-]

    Outputs:
      T1,T2,T6         : Time constants in surge, sway, and yaw [s]
      w3,w4,w5         : Natural frequencies in heave, roll, pitch [rad/s].
                         For a submerged vehicle, w3 is NaN.
      zeta3,zeta4,zeta5: Relative damping ratios in heave, roll, pitch [-].
                         For a submerged vehicle, zeta3 is NaN.
      T3               : Heave time constant [s] for a submerged vehicle.
                         For a floating vessel, T3 is NaN (optional output).

    Optional input:
      printFlag         : Print the modal properties when true (default false)
                          Example: modalFromMDG(M,D,G,1)

    Notes:
      - Assumes strictly 6 DOFs: surge (1), sway (2), heave (3),
        roll (4), pitch (5), yaw (6).
      - Largest modal participation is used to assign each mode
        to its corresponding DOF.
      - Purely real modes correspond to low-frequency rigid-body
        motions; oscillatory modes correspond to hydrostatic restoring.

    Original author: Thor I. Fossen
    Date:      2025-10-01
    Revisions:
      2026-10-04 Added optional printing of modal properties.
                 Added submerged-vehicle modes using the G(3,3) check.
    """
    M = np.asarray(M, dtype=float)
    D = np.asarray(D, dtype=float)
    G = np.asarray(G, dtype=float)
    if M.shape != (6, 6):
        raise ValueError("Expected 6x6 matrices")
    A = np.block(
        [
            [np.zeros((6, 6)), np.eye(6)],
            [-np.linalg.solve(M, G), -np.linalg.solve(M, D)],
        ]
    )
    values, vectors = np.linalg.eig(A)
    heave_restored = abs(G[2, 2]) > 1e-10 * max(1, np.linalg.norm(G))

    def assign(
        dofs: list[int], columns: ArrayLike, quantities: Sequence[Array]
    ) -> list[Array]:
        """Greedily pair each DOF with the mode it participates in the most."""
        results = [np.full(6, np.nan) for _ in quantities]
        magnitude = np.abs(vectors[np.ix_(dofs, columns)])
        for _ in range(min(magnitude.shape)):
            # column-major search, to break ties as MATLAB does
            row, col = np.unravel_index(np.argmax(magnitude.T), magnitude.T.shape)[::-1]
            if not np.isfinite(magnitude[row, col]):
                break
            for result, quantity in zip(results, quantities, strict=True):
                result[dofs[row]] = quantity[col]
            magnitude[row, :] = -np.inf
            magnitude[:, col] = -np.inf
        return results

    aperiodic = np.flatnonzero((np.abs(values.imag) < 1e-8) & (values.real < 0))
    (T,) = assign(
        [0, 1, 5] if heave_restored else [0, 1, 2, 5],
        aperiodic,
        [-1 / values[aperiodic].real],
    )

    oscillatory = np.flatnonzero(values.imag > 0)
    frequency = np.abs(values[oscillatory])
    w, zeta = assign(
        [2, 3, 4] if heave_restored else [3, 4],
        oscillatory,
        [frequency, -values[oscillatory].real / frequency],
    )
    result = (T[0], T[1], T[5], w[2], w[3], w[4], zeta[2], zeta[3], zeta[4], T[2])
    return tuple(float(value) for value in result)


# --- Lift, drag and propulsion -----------------------------------------------


def coeffLiftDrag(
    b: float, S: float, CD_0: float, alpha: ArrayLike, sigma: ArrayLike
) -> tuple[Array, Array]:
    """Return ``(CL, CD)`` for angle of attack ``alpha``.

    ``sigma`` blends the linear lift (0) with the flat-plate model (1).

    MATLAB documentation
    --------------------
    From ``LIBRARY/modeling/coeffLiftDrag.m``:

    [CL,CD] = coeffLiftDrag(b,S,CD_0,alpha,sigma) computes the hydrodynamic
    lift CL(alpha) and drag CD(alpha) coefficients as a function of alpha
    (angle of attack) of a submerged "wing profile" using (Beard and McLain 2012)

     CD(alpha) = CD_p + (CL_0 + CL_alpha * alpha)^2 / (pi * e * AR)
     CL(alpha) = CL_0 + CL_alpha * alpha

    where CD_p is the parasitic drag (profile drag of wing, friction and
    pressure drag of control surfaces, hull, etc.), CL_0 is the zero angle
    of attack lift coefficient, AR = b^2/S is the aspect ratio and e is the
    Oswald efficiency number. For lift it is assumed that

     CL_0 = 0
     CL_alpha = pi * AR / ( 1 + sqrt(1 + (AR/2)^2) );

    implying that for alpha = 0, CD(0) = CD_0 = CD_p and CL(0) = 0. For
    high angles of attack the linear lift model can be blended with a
    nonlinear model to describe stall:

     CL(alpha) = (1-sigma) * CL_alpha * alpha + ...
                 sigma     * 2 * sign(alpha) * sin(alpha)^2 * cos(alpha)

    where 0 <= sigma <= 1 is a blending parameter.

    Outputs:
     CL:      Lift coefficient as a function of alpha
     CD:      Drag coefficient as a function of alpha

    Inputs:
     b:       Wing span (m)
     S:       Wing area (m^2)
     CD_0:    Parasitic drag (alpha = 0), typically 0.1-0.2 for a streamlined body
     alpha:   Angle of attack, scalar or vector (rad)
     sigma:   Blending parameter between 0 and 1, use sigma = 0 for linear lift
     display: Use 1 to plot CD and CL (optionally)

    Examples:

    Cylinder-shaped AUV with length L = 1.8, diameter D = 0.2 and CD_0 = 0.3:
       b = L;
       S = b * D;
       CD_0 = 0.1;
       alpha = (-5:1:80)*pi/180;
       [CL,CD] = coeffLiftDrag(b, S, CD_0, alpha, 0.2, 1)

    Original author: Thor I. Fossen
    Date:      2021-05-25
      2024-10-31 Bug fixes and added plot for optimal alpha corresponding to max(CL/CD)
    """
    alpha = np.asarray(alpha, dtype=float)
    sigma = np.asarray(sigma, dtype=float)
    AR = b**2 / S
    CL_alpha = np.pi * AR / (1 + np.sqrt(1 + (AR / 2) ** 2))
    CL = (1 - sigma) * CL_alpha * alpha + sigma * 2 * np.sign(alpha) * np.sin(
        alpha
    ) ** 2 * np.cos(alpha)
    CD = CD_0 + CL**2 / (np.pi * 0.3 * AR)  # Oswald efficiency factor 0.3
    return CL, CD


def forceLiftDrag(b: float, S: float, CD_0: float, alpha: float, U_r: float) -> Array:
    """6-DOF lift and drag forces at relative speed ``U_r``.

    MATLAB documentation
    --------------------
    From ``LIBRARY/modeling/forceLiftDrag.m``:

    tau_liftdrag = forceLiftDrag(b,S,CD_0,alpha,Ur) computes the hydrodynamic
    lift and drag forces of a submerged "wing profile" for varying angle of
    attack (Beard and McLain 2012). Application:

     M d/dt nu_r + C(nu_r)*nu_r + D*nu_r + g(eta) = tau + tau_liftdrag

    Output:
     tau_liftdrag:  6x1 generalized force vector

    Inputs:
     b:       wing span (m)
     S:       wing area (m^2)
     CD_0:    parasitic drag (alpha = 0), typically 0.1-0.2 for a streamlined body
     alpha:   angle of attack, scalar or vector (rad)
     U_r:     relative speed (m/s)

    Example:

    Cylinder-shaped AUV with length L = 1.8, diameter D = 0.2 and CD_0 = 0.1:
       tau_liftdrag = forceLiftDrag(0.2, 1.8*0.2, 0.1, alpha, U_r)

    Original author: Thor I. Fossen
    Date:      25 April 2021
    """
    CL, CD = coeffLiftDrag(b, S, CD_0, alpha, 0)
    dynamic = 0.5 * mssConstants().rho_water * U_r**2 * S
    F_drag = dynamic * CD
    F_lift = dynamic * CL
    return np.array(
        [
            -np.cos(alpha) * F_drag + np.sin(alpha) * F_lift,
            0,
            -np.sin(alpha) * F_drag - np.cos(alpha) * F_lift,
            0,
            0,
            0,
        ]
    )


def crossFlowDrag(
    L: float,
    B: float,
    T: float,
    nu_r: ArrayLike,
    drag_model: str = "Hoerner",
) -> Array:
    """6-DOF cross-flow drag by strip theory.

    MATLAB documentation
    --------------------
    From ``LIBRARY/modeling/crossFlowDrag.m``:

    tau_crossflow = crossFlowDrag(L,B,T,nu_r,drag_model) computes the cross-flow
    drag integrals for a marine craft using strip theory. Application:

       M * d/dt nu_r + C(nu_r) * nu_r + D * nu_r + g(eta) = tau + tau_crossflow

    Inputs:
      L:  length (m)
      B:  beam (m)   : strip width normal to the heave flow (heave, pitch)
      T:  draft (m)  : strip width normal to the sway flow (sway, yaw)
      nu_r = [u-u_c, v-v_c, w-w_c, p, q, r]': Relative velocity vector
      drag_model (Optionally) : 'Hoerner' (default), 'cylinder'

    Output:
      tau_crossflow = [0 Yh Zh 0 Mh Nh]: Physical drag load on the RHS.
      The corresponding LHS resistance is d(nu_r) = -tau_crossflow.

    The local FSD transverse velocities at [x,0,0] are v_r+x*r and w_r-x*q.
    A strip of length dx meets the sway flow with the projected width T (the
    draft) and the heave flow with the projected width B (the beam), so
      dY = -1/2 rho T Cd |v_r+x*r| (v_r+x*r) dx
      dZ = -1/2 rho B Cd |w_r-x*q| (w_r-x*q) dx
    The strip-width correction leaves results unchanged when B = T, as for
    the circular-cylinder model with B = T = D. The selected drag model's
    2-D coefficient Cd is retained for both directions.

    References:
      Fossen, T. I. (2027). Handbook of Marine Craft Hydrodynamics and Motion
      Control, 3rd ed., John Wiley & Sons Ltd., Chichester, UK.

      DNV (2025). DNV-RP-C205: Environmental Conditions and Environmental
      Loads. Recommended Practice, Edition 2025-04, amended 2026-03.

    Original author: Thor I. Fossen
    Date:       25 Apr 2021
    Revisions:
      2021-01-30 : Extended to include heave and pitch for AUVs
      2025-06-09 : Make different drag models selectable (M. Seidl)
      2026-08-26 : Evaluate 20 strips at their midpoints (J. Harvey)
      2026-10-30 : Align heave strip velocity and pitch moment with FSD axes.
                   Integrated loads for uniform symmetric strips are unchanged.
      2026-11-02 : Use beam B as the strip width for heave and pitch (E. Krizman).
                   Results are unchanged when B = T.
    """
    nu_r = _vector(nu_r)
    if drag_model == "Hoerner":
        Cd_2D = Hoerner(B, T)
    elif drag_model == "cylinder":
        Cd_2D = cylinderDrag(L, B, nu_r)
    else:
        raise ValueError(f"Unsupported drag model {drag_model!r}")

    strips = 20
    dx = L / strips
    xL = -L / 2 + (np.arange(strips) + 0.5) * dx
    _, v_r, w_r, _, q, r = nu_r
    U_h = np.abs(v_r + xL * r) * (v_r + xL * r)
    U_v = np.abs(w_r - xL * q) * (w_r - xL * q)
    k = 0.5 * mssConstants().rho_water * Cd_2D * dx
    return np.array(
        [
            0,
            -k * T * U_h.sum(),
            -k * B * U_v.sum(),
            0,
            k * B * (xL * U_v).sum(),
            -k * T * (xL * U_h).sum(),
        ]
    )


def XuuITTC(
    u_r: float,
    rho: float,
    L: float,
    B: float,
    T: float,
    C_B: float | None = None,
) -> float:
    """Quadratic surge damping coefficient from the ITTC-1957 friction line.

    MATLAB documentation
    --------------------
    From ``LIBRARY/modeling/XuuITTC.m``:

    Xuu = XuuITTC(u_r,rho,L,B,T,C_B) computes the quadratic surge-damping coefficient
    using the ITTC-1957 model-ship correlation line:

      X = Xuu * abs(u_r) * u_r

    The wetted surface of a conventional displacement monohull is estimated
    using the Mumford formula. The Reynolds number is bounded from below
    because the ITTC-1957 line is not applicable at zero or very low speeds.

    Inputs:
      u_r: Relative surge velocity (m/s)
      rho: Water density (kg/m^3)
      L:   Vessel length (m)
      B:   Vessel breadth (m)
      T:   Vessel draught (m)
      C_B: OPTIONAL block coefficient, 0 < C_B <= 1 (default: 0.65)

    Output:
      Xuu: Quadratic surge-damping coefficient (kg/m)

    Original author: Thor I. Fossen
    Date:      2026-09-28
    Revisions:
      2026-09-28: Added input validation and bounded the Reynolds number
      2026-09-28: Replaced the box approximation with the Mumford formula
    """
    if C_B is None:
        C_B = 0.65
    Re = max(L * abs(u_r) / 1e-6, 1e5)
    Cf = 0.075 / (np.log10(Re) - 2) ** 2
    S = 1.025 * L * (C_B * B + 1.7 * T)  # Mumford wetted area
    return float(-0.5 * rho * S * (1 + 0.1) * Cf)


def thrConfig(alpha: Sequence[str | float], l_x: ArrayLike, l_y: ArrayLike) -> Array:
    """3xr thruster configuration matrix.

    Each entry of ``alpha`` is "M" (main propeller), "T" (tunnel thruster) or
    the angle of an azimuth thruster.

    MATLAB documentation
    --------------------
    From ``LIBRARY/modeling/thrConfig.m``:

    T_thr = thrConfig(alpha,lx,ly) computes the thruster configuration matrix
    given by tau = T_thr(alpha) * K_thr * u following the definitions of
    Fossen (2027, Chapter 11)

    Outputs:
      T_thr: Thruster configuration matrix, dimension 3 x length(alpha)

    Inputs:
      alpha: Cell array with arguments, example ['T', 0.7, 'M'] defines the
             first thruster 'T' as a tunnel thruster, the second
             as an azimuth thruster with orientation 0.7 radians, and the
             third 'M' as a main propeller
      l_x:   Vector of thruster/propeller x-coordinates w.r.t the CO
      l_y:   Vector of thruster/propeller y-coordinates w.r.t the CO

    Example: Ship with two main propellers located at [-20 5] and [-20 -5],
    one azimuth thruster located at [10 0], and one bow thruster located at
    [15 0] with azimuth angle 0.1 rad. The thruster configuration matrix is
    computed by

    T_thr = thrConfig( {'M','M',0.1,'T'}, [-20, -20, 10, 15], [5, -5, 0, 0] )
    T_thr =
       1.0000    1.0000    0.9950         0
            0         0    0.0998    1.0000
      -5.0000    5.0000    0.9983   15.0000

    Original author: Thor I. Fossen
    Date:      2024-03-17
    Revisions:
    """
    l_x = _vector(l_x)
    l_y = _vector(l_y)
    T_thr = np.zeros((3, len(alpha)))
    for i, a in enumerate(alpha):
        if isinstance(a, str) and a == "M":
            T_thr[:, i] = [1, 0, -l_y[i]]
        elif isinstance(a, str) and a == "T":
            T_thr[:, i] = [0, 1, l_x[i]]
        else:
            c, s = np.cos(a), np.sin(a)
            T_thr[:, i] = [c, s, l_x[i] * s - l_y[i] * c]
    return T_thr


def wageningen(Ja: float, PD: float, AEAO: float, z: float) -> tuple[float, float]:
    """Return ``(KT, KQ)`` of a Wageningen B-series propeller.

    MATLAB documentation
    --------------------
    From ``LIBRARY/modeling/wageningen.m``:

    [KT, KQ] = wageningen(Ja,PD,AEAO,z) computes the thrust KT and torque KQ
    coefficients of the Wageningen B-series propellers.

    Inputs:
      Ja = Va/(n*D)  : Advance number
      PD             : Pitch/diameter ratio (typically 0.5-2.5)
      AEAO           : Blade area ratio (ratio of expanded blade area to
                     : Propeller disk area)
      z              : Number of propeller blades

    Usage:
     See exWageningen.m

    The B-series propellers were designed and tested at the Netherlands Ship
    Model Basin in Wageningen. The open_water characteristics of 120
    propeller models of the B_series were tested at N.S.M.B. and analyzed
    with multiple polynomial regression analysis. The derived polynomials
    express the thrust and torque coefficients in terms of the number of
    blades, the blade area ratio, the pitch_diameter ratio and the advance
    coefficient.

    Reference:
      Barnitsas, M.M., Ray, D. and Kinley, P. (1981).
      KT, KQ and Efficiency Curves for the Wageningen B-Series Propellers
      http://deepblue.lib.umich.edu/handle/2027.42/3557

    Original author: Thor I. Fossen
    Date:      7 October 2018
    Revisions:
      18 June 2019 - minor updates
    """

    def series(
        c: Sequence[float],
        s: Sequence[float],
        t: Sequence[float],
        u: Sequence[float],
        v: Sequence[float],
    ) -> float:
        return float(
            np.sum(
                np.array(c)
                * Ja ** np.array(s, dtype=float)
                * PD ** np.array(t, dtype=float)
                * AEAO ** np.array(u, dtype=float)
                * z ** np.array(v, dtype=float)
            )
        )

    KT = series(
        wag.WagCThrust_stuv,
        wag.WagThrust_s,
        wag.WagThrust_t,
        wag.WagThrust_u,
        wag.WagThrust_v,
    )
    KQ = series(
        wag.WagCTorque_stuv,
        wag.WagTorque_s,
        wag.WagTorque_t,
        wag.WagTorque_u,
        wag.WagTorque_v,
    )
    return KT, KQ


def GM_surfaced2submerged(
    I_waterplane: float,
    nabla: float,
    zn: float,
    T: float,
    zB_surface: float,
    zB_submerged: float,
    zG: float,
) -> tuple[float, float, float]:
    """Return ``(GM, BM, zB)`` during the transition from surfaced to submerged.

    MATLAB documentation
    --------------------
    From ``LIBRARY/modeling/GM_surfaced2submerged.m``:

    Computes the transverse or longitudinal metacentric height (GM), metacentric
    radius (BM), and the center of buoyancy zB for an underwater vehicle
    based on the submersion level, zn (Fossen 2027, Chapter 4).

      BG = -(zG - zB)
      GM = BM - BG = BM + zG - zB
      GM = BM + KB - KG                    - Alternative formula

      alpha = exp(-5 * (zn / T)^2)         - Smooth transition parameter
      BM = alpha * (I_waterplane / nabla)  - alpha between 0 and 1

    Surfaced vehicle (alpha = 1):
      GM = (I_waterplane / nabla) + zG - zB

    Submerged vehicle (alpha approaches 0):
      GM = zG - zB                          - Since BM approaches 0
         = -BG

    The exponential law is a smooth transition model. Exact hydrostatic
    calculations require the displacement volume, waterplane moment of inertia,
    and center of buoyancy to be computed from the immersed hull geometry.

    INPUTS:
      I_waterplane  - Moment of inertia of the waterplane area. This can be either
                      the transverse moment of inertia (I_T) or longitudinal moment
                      of inertia (I_L), depending on the stability axis.
      nabla         - Displacement volume of the vehicle.
      zn            - Current depth of the vehicle below the waterline.
      T             - Draft of the vehicle at the surface.
      zB_surface    - Downwards position of the CB (zB) relative to the CO when
                      the vehicle is at the surface.
      zB_submerged  - Downwards position of the CB (zB) relative to the CO when
                      the vehicle is fully submerged.
      zG            - Downwards position of the CG (zG) relative to the CO.

    OUTPUTS:
      GM            - The metacentric height for the specified stability axis.
                      Returns GM_T for transverse stability when I_waterplane = I_T,
                      and GM_L for longitudinal  stability when I_waterplane = I_L.
      BM            - The metacentric radius for the specified stability axis.
                      Returns BM_T for transverse stability when I_waterplane = I_T,
                      and BM_L for longitudinal stability when I_waterplane = I_L.
      zB            - The vertical position of the CB (zB) relative to the CO
                      based on the submersion level zn, interpolating between
                      zB_surface and zB_submerged.

    Example calls:

      [GM_T, BM_T, zB] = GM_surfaced2submerged( ...
         I_T, nabla, zn, T, zB_surface, zB_submerged, zG)

      [GM_L, BM_L, zB] = GM_surfaced2submerged( ...
         I_L, nabla, zn, T, zB_surface, zB_submerged, zG)

      See 'exPlotGM.m' for a numerical example showing GM_T as a function of depth.

    Reference:
      Fossen, T. I. (2027). Handbook of Marine Craft Hydrodynamics and Motion
      Control, 3rd ed., John Wiley & Sons Ltd., Chichester, UK.

    Original author: Thor I. Fossen
    Date:      2024-11-08
    Revisions:
    """
    rangeCheck(zn, -10, 10000)  # depth (m)
    rangeCheck(T, 0, 100)  # draft (m)
    alpha = np.exp(-5 * (zn / T) ** 2)
    BM = alpha * (I_waterplane / nabla)
    zB = (1 - alpha) * zB_submerged + alpha * zB_surface
    GM = BM + (zG - zB)  # BG = -(zG - zB), z down
    return float(GM), float(BM), float(zB)
