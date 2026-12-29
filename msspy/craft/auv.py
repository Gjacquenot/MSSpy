"""Autonomous underwater vehicles ported from MSS ``CRAFT/AUV``."""

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..gnc.utils import sat
from ..hydro.maneuvering import computeManeuveringModel
from ..hydro.vessels import loadVessel
from ..ins.functions import gravity
from ..library.constants import mssConstants
from ..library.currents import oceanCurrents
from ..library.kinematics import Smtrx, eulerang, quatern
from ..library.modeling import (
    Dmtrx,
    crossFlowDrag,
    forceLiftDrag,
    gRvect,
    gvect,
    imlay61,
    m2c,
    rbody,
    spheroid,
)

Array = NDArray[np.float64]

_current = oceanCurrents()  # only the stateless constant model is used


def DSRV(x: ArrayLike, u: ArrayLike) -> tuple[Array, float]:
    """Deep submergence rescue vehicle, x = [w, q, x, z, theta], u = delta_s.

    Return ``(xdot, U)``.

    MATLAB documentation
    --------------------
    From ``CRAFT/AUV/models/DSRV.m``:

    [xdot, U] = DSRV(in), with in=[x,u] returns the speed U in m/s
    (optionally) and the time derivative of the state vector
    x = [ w q x z theta ]' for a Deep Submergence Rescue Vehicle (DSRV) of
    length 5.0 m, where

      w:       heave velocity                 (m/s)
      q:       pitch velocity                 (rad/s)
      x:       x-position                     (m)
      z:       z-position, positive downwards (m)
      theta:   pitch angle                    (rad)

    Input:
      u:       delta_s (rad), where delta_s is the stern plane

    Reference:
      A. J. Healey (1992). Marine Vehicle Dynamics Lecture Notes and Problem
      Sets, Naval Postgraduate School (NPS), Monterey, CA.

    Original author: Thor I. Fossen
    Date:      2001-05-12
    Revisions:
      2002-03-01 : Changed sign of Zdelta to positive.
      2003-03-24 : Changed wrong speed 13.5 knots to 8 knots.
      2021-06-21 : Converted to two input arguments [x, u]
      2024-04-20 : Added compatibility to GNU Octave.
    """
    x = np.asarray(x, dtype=float).ravel()
    u = np.asarray(u, dtype=float).ravel()
    if x.size != 5 or u.size != 1:
        raise ValueError("x must have dimension 5 and u dimension 1")
    U0, W0 = 4.11, 0.0
    w, q, theta = x[0], x[1], x[4]
    U = np.sqrt(U0**2 + (W0 + w) ** 2)
    delta_s = sat(u[0], np.deg2rad(30))

    Iy, m = 0.001925, 0.036391
    Mqdot, Zqdot = -0.001573, -0.000130
    Mwdot, Zwdot = -0.000146, -0.031545
    Mq, Zq = -0.01131, -0.017455
    Mw, Zw = 0.011175, -0.043938
    Mtheta = -0.156276 / U**2
    Mdelta, Zdelta = -0.012797, 0.027695

    m11, m12 = m - Zwdot, -Zqdot
    m21, m22 = -Mwdot, Iy - Mqdot
    detM = m11 * m22 - m12 * m21
    Z = Zq * q + Zw * w + Zdelta * delta_s
    M = Mq * q + Mw * w + Mtheta * theta + Mdelta * delta_s
    xdot = np.array(
        [
            (m22 * Z - m12 * M) / detM,
            (-m21 * Z + m11 * M) / detM,
            np.cos(theta) * U0 + np.sin(theta) * w,
            -np.sin(theta) * U0 + np.cos(theta) * w,
            q,
        ]
    )
    return xdot, U


def remus100(
    x: ArrayLike | None = None,
    ui: ArrayLike | None = None,
    Vc: float = 0.0,
    betaVc: float = 0.0,
    vD_c: float = 0.0,
) -> tuple[Array, float, Array]:
    """Remus 100 AUV. Return ``(xdot, U, M)``.

    ``x`` has 12 (Euler angles) or 13 (quaternion) states and
    ``ui = [delta_r, delta_s, n]`` with n in rpm. ``remus100()`` uses zeros.

    MATLAB documentation
    --------------------
    From ``CRAFT/AUV/models/remus100.m``:

    The length of the Remus 100 AUV is 1.6 m, the cylinder diameter is 19 cm
    and the mass of the vehicle is 31.9 kg. The maximum speed of 2.5 m/s is
    obtained when the propeller runs at 1525 rpm in zero currents. The
    function returns the time derivative xdot of the state vector:

      x = [ u v w p q r x y z phi theta psi ]', alternatively
      x = [ u v w p q r x y z eta eps1 eps2 eps3 ]'

    in addition to the speed U in m/s (optionally). The state vector can be
    of dimension 12 (Euler angles) or 13 (unit quaternions):

      u:       Surge velocity          (m/s)
      v:       Sway velocity           (m/s)
      w:       Heave velocity          (m/s)
      p:       Roll rate               (rad/s)
      q:       Pitch rate              (rad/s)
      r:       Yaw rate                (rad/s)
      x:       North position          (m)
      y:       East position           (m)
      z:       Downwards position      (m)
      phi:     Roll angle              (rad)
      theta:   Pitch angle             (rad)
      psi:     Yaw angle               (rad)

    For the unit quaternion representation, the last three arguments of the
    x-vector, the Euler angles (phi, theta, psi), are replaced by the unit
    quaternion quat = [eta, eps1, eps2, eps3]'. This increases the dimension of
    the state vector from 12 to 13.

    The control inputs are one tail rudder, two stern planes and a single-screw
    propeller:

      ui = [ delta_r delta_s n ]'  where

       delta_r:   Rudder angle (rad)
       delta_s:   Stern plane angle (rad)
       n_p:       Propeller revolution (RPM)

    The arguments Vc (m/s), betaVc (rad), vD_c (m/s) are optional arguments for
    a constant ocean current in NED. Vc is the horizontal speed, betaVc is
    the azimuth towards which the current flows, and vD_c is positive down:

       v_c^n = [Vc * cos(betaVc), Vc * sin(betaVc), vD_c]'

    The horizontal speed and vertical component are converted to total speed
    and elevation for oceanCurrents, which rotates the current using the full
    Euler-angle or quaternion attitude and computes its BODY derivative.
    SIMremus100 supplies a steady or bounded stochastic current. Its
    remus100WithWaves wrapper adds first-order excitation and second-order
    mean drift at CO through the analytical mass matrix M. The Capytaine
    data supply these wave loads, with depth attenuation in the simulator.

    Example usage:
      [~,~,M] = remus100()                         : Return the 6x6 mass matrix M
      [xdot,U] = remus100(x,ui,Vc,betaVc,vD_c)     : 3-D ocean currents
      [xdot,U] = remus100(x,ui,Vc,betaVc)          : 2-D ocean currents
      [xdot,U] = remus100(x,ui)                    : No ocean currents
      xdot = remus100(x,ui)                        : No ocean currents

    Original author: Thor I. Fossen
    Date:      2021-05-27
    Revisions:
      2021-08-24  Ocean currents are now expressed in NED
      2021-10-21  imlay61.m is called using the relative velocity
      2021-12-30  Added the time derivative of the current velocity
      2022-02-01  Updated lift and drag forces
      2022-05-06  Calibration of drag and propulsion forces using data from
                  Allen et al. (2000)
      2022-06-08  Added compatibility for unit quaternions in addition to the
                  Euler angle representation
      2022-10-16  Added vertical currents
      2023-05-02  Corrected the rudder area A_r
      2023-10-07  Scaled down the propeller roll-induced moment
      2024-02-09  Updated rudder and stern-plane areas
      2024-02-13  Calibration of the model parameters
      2024-06-23  Corrected sign of tau(5). A positive delta_s will result in a
                  negative pitch and negative Z_s. Hence, tau(5) = -x_s * Z_s
                  when x_s < 0.
      2025-04-25 Added empty call: [~,~,M] = remus100(), and minor bug fixes.
      2025-06-09 Change cross-flow drag to cylinder model (M. Seidl).
      2026-08-26 Use through-water speed for propulsion and damping (J. Harvey).
      2026-11-02 Corrected sign of tau(4): the roll moment on the hull is the
                 reaction to the propeller torque, tau(4) = -K_prop/10.
      2026-11-02 Use oceanCurrents for the full-attitude current velocity and
                 derivative, retaining the horizontal-speed/w_c interface.
      2026-12-25 SIMremus100 adds depth-attenuated first-order wave excitation
                 and second-order mean drift through the analytical M.

    References:
      B. Allen, W. S. Vorus and T. Prestero, "Propulsion system
          performance enhancements on REMUS AUVs," OCEANS 2000 MTS/IEEE
          Conference and Exhibition. Conference Proceedings, 2000,
          pp. 1869-1873 vol.3, doi: 10.1109/OCEANS.2000.882209.
      T. Prestero (2001). Verification of a six-degree of freedom simulation
          model for the REMUS autonomous underwater vehicle. MSc thesis, MIT/WHOI,
          Sec. 4.6.2.
      T. I. Fossen (2027). Handbook of Marine Craft Hydrodynamics and
          Motion Control. 3rd. Edition, Wiley. URL: www.fossen.biz/wiley
    """
    x = np.zeros(12) if x is None else np.asarray(x, dtype=float).ravel()
    ui = np.zeros(3) if ui is None else np.asarray(ui, dtype=float).ravel()
    if ui.size != 3:
        raise ValueError("u-vector must have dimension 3")
    if x.size not in (12, 13):
        raise ValueError("x-vector must have dimension 12 or 13")

    g_mu = gravity(np.deg2rad(63.446827))
    rho = mssConstants().rho_water
    nu = x[:6]
    delta_max = np.deg2rad(20)
    delta_r = sat(ui[0], delta_max)
    delta_s = sat(ui[1], delta_max)
    n_p = sat(ui[2], 1525) / 60

    nu_c, Dnu_c = _current(
        np.hypot(Vc, vD_c), betaVc, np.arctan2(vD_c, Vc), x[9:], nu[3:6]
    )
    nu_r = nu - nu_c
    alpha = np.arctan2(nu_r[2], nu_r[0])
    U_r = np.linalg.norm(nu_r[:3])
    U = np.linalg.norm(nu[:3])

    L_auv, D_auv = 1.6, 0.19
    S = 0.7 * L_auv * D_auv
    a, b = 1.0096 * L_auv / 2, 1.0096 * D_auv / 2
    r44 = 0.3
    r_bG = np.array([0, 0, 0.02])
    r_bB = np.zeros(3)
    CD_0 = 0.42 * np.pi * b**2 / S

    # Propeller
    D_prop, t_prop = 0.14, 0.1
    Va = 0.944 * U_r
    Ja_max, KT_0, KQ_0, KT_max, KQ_max = 0.6632, 0.4566, 0.0700, 0.1798, 0.0312
    X_prop = rho * D_prop**4 * KT_0 * abs(n_p) * n_p
    K_prop = rho * D_prop**5 * KQ_0 * abs(n_p) * n_p
    if n_p > 0:
        advance = (Va / D_prop) * abs(n_p) / Ja_max
        X_prop += rho * D_prop**4 * (KT_max - KT_0) * advance
        K_prop += rho * D_prop**5 * (KQ_max - KQ_0) * advance

    # Fins
    S_fin = 0.00665
    A_r = A_s = 2 * S_fin
    CL_delta_r, CL_delta_s = 0.5, 0.7
    x_r = x_s = -a

    MRB, CRB = spheroid(a, b, nu[3:6], r_bG)
    MA, CA = imlay61(a, b, nu_r, r44)
    for i, j in ((4, 2), (4, 0), (5, 0), (5, 1)):
        CA[i, j] = CA[j, i] = 0
    M = MRB + MA
    C = CRB + CA

    W = MRB[0, 0] * g_mu
    B = W
    D = Dmtrx([20, 20, 1], [0.3, 0.8], MRB, MA, [W, *r_bG, *r_bB])
    D[0, 0] = D[0, 0] * np.exp(-3 * U_r)

    tau_liftdrag = forceLiftDrag(D_auv, S, CD_0, alpha, U_r)
    tau_crossflow = crossFlowDrag(L_auv, D_auv, D_auv, nu_r, "cylinder")

    J, R, _ = quatern(x[9:13]) if x.size == 13 else eulerang(*x[9:12])
    g = gRvect(W, B, R, r_bG, r_bB)

    U_rh = np.hypot(nu_r[0], nu_r[1])
    U_rv = np.hypot(nu_r[0], nu_r[2])
    X_r = -0.5 * rho * U_rh**2 * A_r * CL_delta_r * delta_r**2
    X_s = -0.5 * rho * U_rv**2 * A_s * CL_delta_s * delta_s**2
    Y_r = -0.5 * rho * U_rh**2 * A_r * CL_delta_r * delta_r
    Z_s = -0.5 * rho * U_rv**2 * A_s * CL_delta_s * delta_s
    tau = np.array(
        [
            (1 - t_prop) * X_prop + X_r + X_s,
            Y_r,
            Z_s,
            -K_prop / 10,  # scaled by 10 to match the data
            -x_s * Z_s,
            x_r * Y_r,
        ]
    )

    total = tau + tau_liftdrag + tau_crossflow - C @ nu_r - D @ nu_r - g
    xdot = np.concatenate((Dnu_c + np.linalg.solve(M, total), J @ nu))
    return xdot, U, M


def npsauv(
    x: ArrayLike | None = None,
    ui: ArrayLike | None = None,
    Vc: float = 0.0,
    betaVc: float = 0.0,
    vD_c: float = 0.0,
) -> tuple[Array, float, Array, Array | None]:
    """NPS AUV II (Healey and Lienard). Return ``(xdot, U, M, B_delta)``.

    ``x`` has 17 states and ``ui = [delta_r, delta_s, delta_bp, delta_bs, n]``.
    ``B_delta`` is only given by ``npsauv()``, as upstream.

    MATLAB documentation
    --------------------
    From ``CRAFT/AUV/models/npsauv.m``:

    [xdot, U, M, B_delta] = npsauv(x, ui) returns the time derivative of the
    state vector: x = [u v w p q r xpos ypos zpos phi theta psi delta_r
    delta_s delta_bp delta_bs n_p]', speed U in m/s (optionally), the 6x6 mass
    matrix M (optionally), and the 2x4 input matrix B_delta (optionally) in
    pitch and yaw for an Autonomous Underwater Vehicle (AUV) at the Naval
    Postgraduate School (Healey and Lienard (1993). The length of the AUV is
    5.3 m and the mass is 5443 kg, while the state vector is defined by:

      u:        Surge velocity              (m/s)
      v:        Sway velocity               (m/s)
      w:        Heave velocity              (m/s)
      p:        Roll rate                   (rad/s)
      q:        Pitch rate                  (rad/s)
      r:        Yaw rate                    (rad/s)
      xpos:     Position in x-direction     (m)
      ypos:     Position in y-direction     (m)
      zpos:     Position in z-direction     (m)
      phi:      Roll angle                  (rad)
      theta:    Pitch angle                 (rad)
      psi:      Yaw angle                   (rad)
      delta_r:  Rudder angle                (rad)
      delta_s:  Stern plane                 (rad)
      delta_bp: Port bow plane              (rad)
      delta_bs: Starboard bow plane         (rad)
      n_p       Propeller speed             (rpm)

    Input commands:
      ui = [ delta_r_com delta_s_com delta_bp_com delta_bs_com n_com ]'

      delta_r_com:    Rudder angle command          (rad)
      delta_s_com:    Stern plane command           (rad)
      delta_bp_com:   Port bow plane command        (rad)
      delta_bs_com:   Starboard bow plane command   (rad)
      n_com:          Propeller shaft speed command (rpm)

    The arguments Vc (m/s), betaVc (rad), vD_c (m/s) are optional arguments for
    a constant current in NED. Vc is the horizontal speed, betaVc is the
    azimuth towards which the current flows, and vD_c is positive down:

       v_c^n = [Vc * cos(betaVc), Vc * sin(betaVc), vD_c]'.

    oceanCurrents rotates this current by the full attitude and computes
    its BODY derivative. SIMnpsauv supplies bounded stochastic current inputs.

    Example usage:
      [~,~,M,B_delta] = npsauv() : Return the 6x6 mass matrix M and 2x4
                                   input matrix B_delta
      [xdot, U] = npsauv(x,ui)   : Return xdot and U, no ocean currents
      xdot = npsauv(x,ui)        : Return xdot, no ocean currents
      xdot = npsauv(x,ui,Vc,betaVc,vD_c) : Return xdot, 3-D currents
      xdot = npsauv(x,ui,Vc,betaVc)     : Return xdot, horizontal currents

    M-file Simulators:
      SIMnpsauv.m : Script demonstrating MIMO PID heading and depth control
                    as well as 3-D ALOS path-following control.

    Reference:
      A. J. Healey and Lienard, D. (1993). Multivariable Sliding Mode Control
        for Autonomous Diving and Steering of Unmanned Underwater Vehicles,
        IEEE Journal of Ocean Engineering 18(3):327-339.

    Original author: Thor I. Fossen
    Date:      2024-06-03
    Revisions: 2025-06-05 : Corrected the sign of Cz (crossflow drag).
               2026-11-02 : Corrected the sign of w_r in the pitch moment Cm
                            (crossflow drag), now consistent with Cz.
               2026-11-02 : Use oceanCurrents for the full-attitude current
                            velocity and derivative. Use through-water surge
                            velocity in the propeller advance ratio and slip.
    """
    at_rest = x is None
    x = np.zeros(17) if x is None else np.asarray(x, dtype=float).ravel()
    ui = np.zeros(5) if ui is None else np.asarray(ui, dtype=float).ravel()
    if x.size != 17:
        raise ValueError("x-vector must have dimension 17")
    if ui.size != 5:
        raise ValueError("u-vector must have dimension 5")

    u, v, w, p, q, r = x[:6]
    phi, theta, psi = x[9:12]
    U = np.sqrt(u**2 + v**2 + w**2)

    nu_c, Dnu_c = _current(
        np.hypot(Vc, vD_c), betaVc, np.arctan2(vD_c, Vc), x[9:12], x[3:6]
    )
    u_r, v_r, w_r = u - nu_c[0], v - nu_c[1], w - nu_c[2]

    max_u = [*[np.deg2rad(20)] * 4, 1500]
    u_actual = sat(x[12:17], max_u)
    udot = (ui - u_actual) / 0.1
    delta_r, delta_s, delta_bp, delta_bs = u_actual[:4]
    n_p = u_actual[4] / 60 * 2 * np.pi

    constant = mssConstants()
    L, g = 5.3, constant.g
    xG, yG, zG = 0.0, 0.0, 0.061
    W = B = 53400.0
    rho = constant.rho_water
    mass = W / g
    Ix, Iy, Iz = 2038.0, 13587.0, 13587.0
    Ixy = Iyz = Ixz = -13.58
    Cdy, Cdz = 0.5, 0.6
    r_bb = np.zeros(3)
    r_bg = np.array([xG, yG, zG])

    Tinv = np.diag([1, 1, 1, L, L, L])
    r2, r3, r4, r5 = ((1 / 2) * rho * L**n for n in (2, 3, 4, 5))
    m = mass / r3

    # Hydrodynamic coefficients
    Xpp = 0.007
    Xqq = -0.015
    Xrr = 0.004
    Xpr = 0.00075
    Xudot = -0.0076
    Xwq = -0.2
    Xvp = -0.003
    Xvr = 0.02
    Xqds = 0.025
    Xqdb2 = -0.0013
    Xrdr = -0.001
    Xvv = 0.053
    Xww = 0.17
    Xvdr = 0.0017
    Xwds = 0.046
    Xwdb2 = 0.005
    Xdsds = -0.01
    Xdrdr = -0.01
    Xqdsn = 0.002
    Xwdsn = 0.0035
    Xdsdsn = -0.0016
    Ypdot = 0.00012
    Yrdot = 0.0012
    Ypq = 0.004
    Yqr = -0.0065
    Yvdot = -0.055
    Yp = 0.003
    Yr = 0.03
    Yvq = 0.024
    Ywp = 0.23
    Ywr = -0.019
    Yv = -0.1
    Yvw = 0.068
    Ydr = 0.027
    Zqdot = -0.0068
    Zpp = 0.00013
    Zpr = 0.0067
    Zrr = -0.0074
    Zwdot = -0.24
    Zq = -0.14
    Zvp = -0.048
    Zvr = 0.045
    Zw = -0.3
    Zvv = -0.068
    Zds = -0.073
    Zdb2 = -0.013
    Zqn = -0.0029
    Zwn = -0.0051
    Zdsn = -0.01
    Kpdot = -0.001
    Krdot = -3.4e-05
    Kpq = -6.9e-05
    Kqr = 0.017
    Kvdot = 0.00012
    Kp = -0.011
    Kr = -0.00084
    Kvq = -0.0051
    Kwp = -0.00013
    Kwr = 0.014
    Kv = 0.0031
    Kvw = -0.19
    Kdb2 = 0.0
    Kpn = -0.00057
    Kprop = 0.0
    Mqdot = -0.017
    Mpp = 5.3e-05
    Mpr = 0.005
    Mrr = 0.0029
    Mwdot = -0.0068
    Muq = -0.068
    Mvp = 0.0012
    Mvr = 0.017
    Muw = 0.1
    Mvv = -0.026
    Mds = -0.041
    Mdb2 = 0.0035
    Mqn = -0.0016
    Mwn = -0.0029
    Mdsn = -0.0052
    Npdot = -3.4e-05
    Nrdot = -0.0034
    Npq = -0.021
    Nqr = 0.0027
    Nvdot = 0.0012
    Np = -0.00084
    Nr = -0.016
    Nvq = -0.01
    Nwp = -0.017
    Nwr = 0.0074
    Nv = -0.0074
    Nvw = -0.027
    Ndr = -0.013
    Nprop = 0.0

    I_g = np.array([[Ix, -Ixy, -Ixz], [-Ixy, Iy, -Iyz], [-Ixz, -Iyz, Iz]])
    MRB = np.block([[mass * np.eye(3), -mass * Smtrx(r_bg)], [mass * Smtrx(r_bg), I_g]])
    MA = -np.array(
        [
            [Xudot, 0, 0, 0, 0, 0],
            [0, Yvdot, 0, Ypdot, 0, Yrdot],
            [0, 0, Zwdot, 0, Zqdot, 0],
            [0, Kvdot, 0, Kpdot, 0, Krdot],
            [0, 0, Mwdot, 0, Mqdot, 0],
            [0, Nvdot, 0, Npdot, 0, Nrdot],
        ]
    )
    MA = r3 * Tinv @ MA @ Tinv
    M = MRB + MA

    # Control forces and moments
    Cd0, eps_prop = 0.00385, 1e-10
    prop = 0.012 * n_p / (u_r + eps_prop)
    Xprop = Cd0 * (abs(prop) * prop - 1)
    Ct = 0.008 * L**2 * abs(prop) * prop / 2
    Ct1 = 0.008 * L**2 / 2
    epsilon = -1 + np.sign(n_p) / np.sign(u_r + eps_prop) * (np.sqrt(Ct + 1) - 1) / (
        np.sqrt(Ct1 + 1) - 1 + eps_prop
    )

    tau1 = (
        r3
        * (
            Xrdr * u_r * r * delta_r
            + (Xqds * delta_s + Xqdb2 * delta_bp + Xqdb2 * delta_bs) * u_r * q
        )
        + r2
        * (
            Xvdr * u_r * v_r * delta_r
            + (Xwds * delta_s + Xwdb2 * delta_bs + Xwdb2 * delta_bp) * u_r * w_r
            + (Xdsds * delta_s**2 + Xdrdr * delta_r**2) * u_r**2
        )
        + r3 * Xqdsn * u_r * q * delta_s * epsilon
        + r2 * (Xwdsn * u_r * w_r * delta_s + Xdsdsn * u_r**2 * delta_s**2) * epsilon
        + r2 * u_r**2 * Xprop
    )
    tau2 = r2 * Ydr * u_r**2 * delta_r
    tau3 = (
        r2 * u_r**2 * (Zds * delta_s + Zdb2 * delta_bs + Zdb2 * delta_bp)
        + r3 * Zqn * u_r * q * epsilon
        + r2 * (Zwn * u_r * w_r + Zdsn * u_r**2 * delta_s) * epsilon
    )
    tau4 = (
        r4 * Kpn * u_r * p * epsilon
        + r3 * u_r**3 * Kprop
        + r3 * u_r**2 * (Kdb2 * delta_bp + Kdb2 * delta_bs)
    )
    tau5 = (
        r4 * Mqn * u_r * q * epsilon
        + r3 * (Mwn * w_r * u_r + Mdsn * u_r**2 * delta_s) * epsilon
        + r3 * u_r**2 * (Mds * delta_s + Mdb2 * delta_bp + Mdb2 * delta_bs)
    )
    tau6 = r3 * u_r**2 * Nprop + r3 * u_r**2 * Ndr * delta_r
    tau_control = np.array([tau1, tau2, tau3, tau4, tau5, tau6])

    B_delta = None
    if at_rest:
        B_delta = np.array(
            [
                [0, r3 * Mdsn * epsilon + r3 * Mds, r3 * Mdb2, r3 * Mdb2],
                [r3 * Ndr, 0, 0, 0],
            ]
        )

    # Cross-flow drag by strip theory
    dxL = L / 10
    xL = -L / 2 + np.arange(11) * dxL
    Hx = Bx = 0.53
    v_s, w_s = v_r + xL * r, w_r - xL * q
    Ucf = np.sqrt(v_s**2 + w_s**2) + 1e-6
    drag = Cdy * Hx * v_s**2 + Cdz * Bx * w_s**2
    Cy = np.sum(dxL * drag * v_s / Ucf)
    Cz = np.sum(dxL * drag * w_s / Ucf)
    Cm = np.sum(dxL * drag * -w_s / Ucf * xL)
    Cn = np.sum(dxL * drag * v_s / Ucf * xL)
    tau_crossflow = (rho / 2) * np.array([0, -Cy, -Cz, 0, -Cm, -Cn])

    tau_hydrostatic = -gvect(W, B, theta, phi, r_bg, r_bb)

    X_h = (
        r2 * (Xvv * v_r**2 + Xww * w_r**2)
        + r3 * ((m + Xvr) * v_r * r + (Xwq - m) * w_r * q + Xvp * v_r * p)
        + r4
        * (
            (m * xG / L + Xqq) * q**2
            + (m * xG / L + Xrr) * r**2
            - m * yG / L * p * q
            + (Xpr - m * zG / L) * p * r
            + Xpp * p**2
        )
    )
    Y_h = (
        r2 * (Yv * u_r * v_r + Yvw * v_r * w_r)
        + r3
        * (Yp * u_r * p + Yr * u_r * r + Yvq * v_r * q + Ywp * w_r * p + Ywr * w_r * r)
        + r4 * (Ypq * p * q + Yqr * q * r)
        - mass * (u_r * r - w_r * p + xG * p * q - yG * (p**2 + r**2) + zG * q * r)
    )
    Z_h = (
        r2 * (Zw * w_r * u_r + Zvv * v_r**2)
        + r3 * (Zq * u_r * q + Zvp * v_r * p + Zvr * v_r * r)
        + r4 * (Zpp * p**2 + Zpr * p * r + Zrr * r**2)
        + mass * (v_r * p - u_r * q + xG * p * r + yG * q * r - zG * (p**2 + q**2))
    )
    K_h = (
        r3 * (Kv * u_r * v_r + Kvw * v_r * w_r)
        + r4
        * (Kp * u_r * p + Kr * u_r * r + Kvq * v_r * q + Kwp * w_r * p + Kwr * w_r * r)
        + r5 * (Kpq * p * q + Kqr * q * r)
        + (Iy - Iz) * q * r
        - Ixy * p * r
        - (r**2 - q**2) * Iyz
        + Ixz * p * q
        - mass * (yG * (v_r * p - u_r * q) - zG * (u_r * r - w_r * p))
    )
    M_h = (
        r3 * (Muw * u_r * w_r + Mvv * v_r**2)
        + r4 * (Muq * u_r * q + Mvp * v_r * p + Mvr * v_r * r)
        + r5 * (Mpp * p**2 + Mpr * p * r + Mrr * r**2)
        - (Iz - Ix) * p * r
        + Ixy * q * r
        - Iyz * p * q
        - (p**2 - r**2) * Ixz
        + mass * (xG * (v_r * p - u_r * q) - zG * (w_r * q - v_r * r))
    )
    N_h = (
        r3 * (Nv * u_r * v_r + Nvw * v_r * w_r)
        + r4
        * (Np * u_r * p + Nr * u_r * r + Nvq * v_r * q + Nwp * w_r * p + Nwr * w_r * r)
        + r5 * (Npq * p * q + Nqr * q * r)
        + (Ix - Iy) * p * q
        + (p**2 - q**2) * Ixy
        + Iyz * p * r
        - Ixz * q * r
        - mass * (xG * (u_r * r - w_r * p) - yG * (w_r * q - v_r * r))
    )
    tau_hydrodynamic = np.array([X_h, Y_h, Z_h, K_h, M_h, N_h])

    J = eulerang(phi, theta, psi)[0]
    total = tau_control + tau_hydrodynamic + tau_crossflow + tau_hydrostatic
    xdot = np.concatenate((Dnu_c + np.linalg.solve(M, total), J @ x[:6], udot))
    return xdot, U, M, B_delta


class lauvMarie:
    """Light autonomous underwater vehicle LAUV Marie, from its Capytaine data.

    MATLAB documentation
    --------------------
    From ``CRAFT/AUV/models/lauvMarie.m``:

    lauvMarie  Unified 6-DOF seakeeping and maneuvering model for LAUV Marie.
    xdot = lauvMarie(x,tau_ext,Vc,betaVc,vD_c,w0_spectrum) returns the
    derivative of a 12-state, 6-DOF model expressed in forward-starboard-down
    (FSD) body axes and North-East-Down (NED) navigation coordinates.

    The model combines seakeeping hydrodynamics and nonlinear maneuvering
    forces in one time-domain equation. Frequency-dependent added mass and
    potential damping from the MSS-Capytaine LAUV_marie data set are reduced
    to constant, spectrum-dependent matrices using the power-based method:

        M = MRB + A_eq,                 D = B_eq + Bv

    A_eq and B_eq are weighted by the normalized Pierson-Moskowitz spectrum
    in Fossen (2025), Eq. (7), with frequency parameter w0_spectrum.
    The reduction preserves the spectrum-
    weighted kinetic-energy and dissipation properties of the original
    frequency-dependent model. This supplies a maneuvering model that remains
    consistent with the selected seakeeping condition without introducing a
    separate radiation-memory state model.

    The relative-velocity equations have the form:

        eta_dot = J(eta) * nu

        M * nu_r_dot + (CRB + CA) * nu_r + D(nu_r) * nu_r + g(eta)
            = tau_ext + tau_crossflow + tau_liftdrag

    with the current-acceleration correction included when converting from
    nu_r_dot to nu_dot. Here nu_r is the body velocity relative to the ocean
    current. tau_ext is supplied by the caller and can contain actuator,
    control, and first-order wave-excitation forces and moments. Wave-force
    RAO evaluation, directional spreading, and depth attenuation are handled
    outside this function, for example by SIMlauvMarie.

    POWER-BASED AND VISCOUS DAMPING
      The constant potential-flow matrices A_eq and B_eq are computed by
      computeManeuveringModel. The additional diagonal viscous matrix Bv uses
      target aperiodic time constants T_1236 for surge, sway, heave, and yaw,
      together with damping-ratio increments delta_zeta_45 for roll and pitch.
      The current nominal values are:

          T_1236        = [50 5 5 5] seconds
          delta_zeta_45 = [0.2 0.2]

      These quantities are engineering model parameters, not immutable vehicle
      properties. They can be identified or calibrated using captive tests,
      free-decay tests, towing-tank measurements, or full-scale input-output
      data. Calibration should cover the speeds, depths, and sea states for
      which the model will be used.

    NONLINEAR MANEUVERING TERMS
      The constant power-based model is augmented by:
        - exponential blending of linear surge damping at increasing speed;
        - quadratic roll, pitch, and yaw damping multipliers;
        - strip-wise cross-flow drag using a circular-cylinder section model;
        - angle-of-attack-dependent lift and drag; and
        - nonlinear rigid-body and added-mass Coriolis-centripetal terms.

      The nonlinear damping multipliers, drag coefficients, and lift/drag
      parameters are also calibratable. The supplied values are baseline
      assumptions for the idealized LAUV geometry and should be validated
      against experiments before quantitative prediction or controller tuning.

    MODELING ASSUMPTIONS
      The hydrodynamic data represent an idealized, bare LAUV Marie hull and do
      not include fins, antennas, sonar heads, or the propeller. Selected
      added-mass Coriolis couplings are suppressed because retaining them
      without the missing stabilizing appendage derivatives would produce an
      unbalanced Munk-moment model. Neutral buoyancy is assumed, with restoring
      moments produced by the specified CG-CB separation. Actuator forces,
      actuator dynamics, and first-order wave loads must be included through
      tau_ext. Consequently, this is a unified reduced-order seakeeping and
      maneuvering model, but it is not a validated digital twin of the vehicle.

    INPUTS
      x             12x1 state vector
                    [u v w p q r north east down phi theta psi]'. Linear and
                    angular velocities are in m/s and rad/s; NED positions and
                    Euler angles are in m and rad.
      tau_ext       6x1 external generalized force/moment vector
                    [X Y Z K M N]' in N and N m. It normally contains the sum
                    of control/propulsion loads and first-order wave loads.
      Vc            Horizontal ocean-current speed (m/s).
      betaVc        Horizontal current direction in NED coordinates (rad).
      vD_c          NED vertical ocean-current velocity, positive down (m/s).
      w0_spectrum   PM frequency parameter (rad/s) used for the power-based
                    reduction of added mass and potential damping. The
                    simulator also uses this input as its JONSWAP excitation peak.
                    Defaults to 1 rad/s when omitted or empty.

    The current is constant in NED. Its horizontal speed and positive-down
    vertical component are converted to total speed and elevation for
    oceanCurrents, which returns the full-attitude BODY velocity and derivative.

    OUTPUT
      xdot          12x1 state derivative [nu_dot; eta_dot]
      vesselOut     Vessel structure with the cached equivalent matrices

    PERSISTENT INITIALIZATION
      The vessel data are loaded on the first call. The equivalent matrices
      are recomputed when w0_spectrum changes. Run "clear lauvMarie" to reload
      an updated MAT-file.

    REFERENCES
      Fossen, T. I. (2025). Maneuvering Coefficient Estimation from Frequency-
      Dependent Added Mass and Damping: A Power-Based Approach. Ocean
      Engineering, 341, 122494.

      Fossen, T. I. (2027). Handbook of Marine Craft Hydrodynamics and Motion
      Control, 3rd ed., John Wiley & Sons Ltd., Chichester, UK.

    Original author: Thor I. Fossen
    Date:      2026-10-14
    Revisions:
      2026-11-02: Use oceanCurrents for the full-attitude current velocity and
                  derivative, retaining the horizontal-speed/w_c interface.
    """

    def __init__(self) -> None:
        self.vessel = None
        self.w0 = None

    def __call__(
        self,
        x: ArrayLike,
        tau_ext: ArrayLike,
        Vc: float = 0.0,
        betaVc: float = 0.0,
        vD_c: float = 0.0,
        w0_spectrum: float = 1.0,
    ) -> tuple[Array, dict]:
        """Return ``(xdot, vessel)`` with x = [nu, eta]."""
        if self.vessel is None:
            vessel = loadVessel("LAUV_marie.mat")
            vessel["powerBased"]["T_1236"] = np.array([50.0, 5, 5, 5])
            vessel["powerBased"]["delta_zeta_45"] = np.array([0.2, 0.2])
            vessel.update(kappa_4=5, kappa_5=5, kappa_6=0)
            self.vessel = vessel
        if w0_spectrum != self.w0:
            powerBased = self.vessel["powerBased"]
            self.vessel = computeManeuveringModel(
                self.vessel,
                w0_spectrum,
                powerBased["T_1236"],
                powerBased["delta_zeta_45"],
            )
            self.w0 = w0_spectrum
        vessel = self.vessel
        main = vessel["main"]

        x = np.asarray(x, dtype=float).ravel()
        tau_ext = np.asarray(tau_ext, dtype=float).ravel()
        nu, eta = x[:6], x[6:12]
        r_bG = np.zeros(3)
        r_bB = np.ravel(main["CB"]) - np.ravel(main["CG"])

        nu_c, nu_c_dot = _current(
            np.hypot(Vc, vD_c), betaVc, np.arctan2(vD_c, Vc), eta[3:6], nu[3:6]
        )
        nu_r = nu - nu_c

        CRB = rbody(main["m"], main["k44"], main["k55"], main["k66"], nu[3:6], r_bG)[1]
        CA = m2c(vessel["MA"], nu_r)
        for i, j in ((4, 2), (4, 0), (5, 0), (5, 1)):
            CA[i, j] = CA[j, i] = 0

        D = vessel["D"].copy()
        D[0, 0] = D[0, 0] * np.exp(-3 * abs(nu_r[0]))
        for i, key in ((3, "kappa_4"), (4, "kappa_5"), (5, "kappa_6")):
            D[i, i] = D[i, i] * (1 + vessel[key] * abs(nu[i]))

        L_auv, D_auv = main["Lpp"], main["T"]
        tau_crossflow = crossFlowDrag(L_auv, main["B"], D_auv, nu_r, "cylinder")
        S = 0.7 * L_auv * D_auv
        CD_0 = 0.42 * np.pi * (D_auv / 2) ** 2 / S
        alpha = np.arctan2(nu_r[2], nu_r[0])
        tau_liftdrag = forceLiftDrag(D_auv, S, CD_0, alpha, np.linalg.norm(nu_r[:3]))

        W = main["m"] * mssConstants().g
        g_eta = gvect(W, W, eta[4], eta[3], r_bG, r_bB)
        nudot = nu_c_dot + vessel["Minv"] @ (
            tau_ext + tau_crossflow + tau_liftdrag - (CRB + CA + D) @ nu_r - g_eta
        )
        J = eulerang(*eta[3:6])[0]
        copy = {k: dict(v) if isinstance(v, dict) else v for k, v in vessel.items()}
        return np.concatenate((nudot, J @ nu)), copy
