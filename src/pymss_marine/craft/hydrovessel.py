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
