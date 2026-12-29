"""Generic model of a vessel with hydrodynamic data, MSS ``CRAFT/hydroVessel.m``."""

from collections.abc import Mapping

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..hydro.vessels import hydrodynamicReference
from ..library.currents import oceanCurrents
from ..library.kinematics import Hmtrx, Smtrx, eulerang
from ..library.modeling import XuuITTC, crossFlowDrag, forceLiftDrag, m2c, rbody

Array = NDArray[np.float64]

_current = oceanCurrents()  # only the stateless constant model is used


def hydroVessel(
    x: ArrayLike,
    tau_ext: ArrayLike,
    vessel: Mapping,
    Vc: float = 0.0,
    betaVc: float = 0.0,
) -> Array:
    """Time derivative of x = [nu, eta] under the force ``tau_ext``.

    ``vessel`` is the output of ``computeManeuveringModel`` with the fields
    ``kappa_4``, ``kappa_5`` and ``kappa_6`` added.

    MATLAB documentation
    --------------------
    From ``CRAFT/hydroVessel.m``:

    xdot = hydroVessel(x,tau_ext,vessel,Vc,betaVc) returns the time derivative
    of a 12-state, 6-DOF vessel model. Body-fixed quantities use the
    forward-starboard-down (FSD) convention. Velocities, model matrices and
    generalized forces use vessel.hydrodynamic_reference. MSS-Capytaine
    data use CG and the bundled WAMIT data use the waterline origin.

    The equations of motion are

      eta_dot = J(eta) * nu
      nu_dot  = nu_c_dot + Minv * (tau_ext + tau_crossflow
                 - (CRB + CA + D_nonlinear) * nu_r - G * eta)

    where nu_r = nu - nu_c is the velocity relative to the ocean current.

    Inputs:
      x:        12x1 state vector
                x = [u v w p q r north east down phi theta psi]'
                Linear and angular velocities are in m/s and rad/s; positions
                and Euler angles are in m and rad, respectively.
      tau_ext:  6x1 external generalized force vector [N; N; N; Nm; Nm; Nm].
                In SIMhydroVessel, tau_ext = tau + tau_wave1 + tau_wave2.
      vessel:   Structure containing the constant maneuvering model:
                  vessel.MRB, vessel.MA  - rigid-body and added-mass matrices
                  vessel.Minv            - inverse total mass matrix
                  vessel.D, vessel.G      - damping and restoring matrices
                  vessel.kappa_4,5,6      - nonlinear damping coefficients
                  vessel.hydrodynamic_reference - 'CG' or 'Waterline'
                  vessel.r_bG            - Waterline-to-CG arm in FSD axes (m)
                  vessel.main             - mass, radii of gyration, density,
                                            dimensions, and hull data
      Vc:       Horizontal ocean-current speed (m/s)
      betaVc:   Current azimuth in NED, towards which the current flows (rad)

    The current is constant and horizontal in NED. oceanCurrents rotates it
    into BODY using the full roll, pitch and yaw attitude and computes its
    BODY derivative consistently with the angular velocity [p q r]'.

    Output:
      xdot:     12x1 state derivative [nu_dot; eta_dot]

    Reference:
      Fossen, T. I. (2027). Handbook of Marine Craft Hydrodynamics and Motion
      Control, 3rd ed., John Wiley & Sons Ltd., Chichester, UK.

    Original author: Thor I. Fossen
    Date:      2026-10-02
    Revisions:
      2026-11-02 : Use oceanCurrents for a constant horizontal NED current,
                   rotated by the full attitude with a consistent derivative.
    """
    x = np.asarray(x, dtype=float).ravel()
    tau_ext = np.asarray(tau_ext, dtype=float).ravel()
    nu, eta = x[:6], x[6:12]
    nu2 = nu[3:6]
    nu_c, nu_c_dot = _current(Vc, betaVc, 0, eta[3:6], nu2)
    nu_r = nu - nu_c

    main = vessel["main"]
    m = main["m"]
    reference, r_bG = hydrodynamicReference(vessel)
    if reference == "Waterline":
        S = Smtrx(r_bG)
        I_G = np.asarray(vessel["MRB"])[3:, 3:] - m * (S.T @ S)
        zero = np.zeros((3, 3))
        CRB_CG = np.block([[m * Smtrx(nu2), zero], [zero, -Smtrx(I_G @ nu2)]])
        H = Hmtrx(r_bG)
        CRB = H.T @ CRB_CG @ H
    else:
        CRB = rbody(m, main["k44"], main["k55"], main["k66"], nu2, r_bG)[1]
    CA = m2c(vessel["MA"], nu_r)

    name = str(main["name"]).lower()
    if name == "semisub":
        Xuu, k_u = 0, 0
    else:
        C_B = None
        if main.get("C_B", 0) > 0:
            C_B = main["C_B"]
        elif main.get("nabla", 0) > 0:
            C_B = min(main["nabla"] / (main["Lpp"] * main["B"] * main["T"]), 1)
        Xuu = XuuITTC(nu_r[0], main["rho"], main["Lpp"], main["B"], main["T"], C_B)
        k_u = 3

    base = np.asarray(vessel["D"], dtype=float)
    D = base.copy()
    D[0, 0] = base[0, 0] * np.exp(-k_u * abs(nu_r[0])) - Xuu * abs(nu_r[0])
    for i, key in ((3, "kappa_4"), (4, "kappa_5"), (5, "kappa_6")):
        D[i, i] = base[i, i] * (1 + vessel[key] * abs(nu[i]))

    tau_liftdrag = np.zeros(6)
    if name == "semisub":  # two pontoons
        tau_crossflow = 2 * crossFlowDrag(115, 18, 10, nu_r, "Hoerner")
    elif name == "lauv_marie":
        for i, j in ((4, 2), (4, 0), (5, 0), (5, 1)):
            CA[i, j] = CA[j, i] = 0
        D[0, 0] = base[0, 0] * np.exp(-k_u * abs(nu_r[0]))
        L_auv, D_auv = main["Lpp"], main["T"]
        tau_crossflow = crossFlowDrag(L_auv, main["B"], D_auv, nu_r, "cylinder")
        S = 0.7 * L_auv * D_auv
        CD_0 = 0.42 * np.pi * (D_auv / 2) ** 2 / S
        alpha = np.arctan2(nu_r[2], nu_r[0])
        tau_liftdrag = forceLiftDrag(D_auv, S, CD_0, alpha, np.linalg.norm(nu_r[:3]))
    else:
        tau_crossflow = crossFlowDrag(
            main["Lpp"], main["B"], main["T"], nu_r, "Hoerner"
        )

    nudot = nu_c_dot + np.asarray(vessel["Minv"]) @ (
        tau_ext
        + tau_crossflow
        + tau_liftdrag
        - (CRB + CA + D) @ nu_r
        - np.asarray(vessel["G"]) @ eta
    )
    J = eulerang(*eta[3:6])[0]
    return np.concatenate((nudot, J @ nu))
