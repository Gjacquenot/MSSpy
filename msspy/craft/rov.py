"""Remotely operated vehicles ported from MSS ``CRAFT/ROV``."""

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..hydro.maneuvering import computeManeuveringModel
from ..hydro.vessels import loadVessel
from ..library.currents import oceanCurrents
from ..library.kinematics import eulerang
from ..library.modeling import gvect, m2c, rbody

Array = NDArray[np.float64]


def _copy(vessel: dict) -> dict:
    """Copy the structure, so that the caller cannot change the cached one."""
    return {k: dict(v) if isinstance(v, dict) else v for k, v in vessel.items()}


class _ROV:
    _file: str

    def __init__(self) -> None:
        self.vessel = None
        self.w0 = None
        self._current = oceanCurrents()

    def _thrusters(self, CG: Array) -> Array:
        raise NotImplementedError

    def __call__(
        self,
        x: ArrayLike,
        tau_ext: ArrayLike,
        Vc: float = 0.0,
        betaVc: float = 0.0,
        vD_c: float = 0.0,
        w0_spectrum: float = 1.0,
    ) -> tuple[Array, dict, Array]:
        """Return ``(xdot, vessel, B)`` with x = [nu, eta].

        ``tau_ext`` is the generalized force and ``B`` the thruster
        configuration matrix.
        """
        if self.vessel is None:
            self.vessel = loadVessel(self._file)
            main = self.vessel["main"]
            self.r_bB = np.ravel(main["CB"]) - np.ravel(main["CG"])
            self.B = self._thrusters(np.ravel(main["CG"]))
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

        nu_c, nu_c_dot = self._current(
            np.hypot(Vc, vD_c), betaVc, np.arctan2(vD_c, Vc), eta[3:6], nu[3:6]
        )
        nu_r = nu - nu_c

        CRB = rbody(main["m"], main["k44"], main["k55"], main["k66"], nu[3:6], r_bG)[1]
        CA = m2c(vessel["MA"], nu_r)
        kappa = np.ravel(vessel["powerBased"]["nonlinear_456"])
        D = vessel["D"].copy()
        for i in range(3, 6):
            D[i, i] = D[i, i] * (1 + kappa[i - 3] * abs(nu_r[i]))

        W = main["m"] * main["g"]
        buoyancy = main["rho"] * main["g"] * main["nabla"]
        g_eta = gvect(W, buoyancy, eta[4], eta[3], r_bG, self.r_bB)
        nudot = nu_c_dot + vessel["Minv"] @ (tau_ext - (CRB + CA + D) @ nu_r - g_eta)
        J = eulerang(*eta[3:6])[0]
        return np.concatenate((nudot, J @ nu)), _copy(vessel), self.B.copy()


class blueROV2(_ROV):
    """BlueROV2 with six thrusters."""

    _file = "blueROV2.mat"

    def _thrusters(self, CG: Array) -> Array:
        position = np.array(
            [
                [0.1558, 0.1558, -0.1535, -0.1535, 0.0092, 0.0092],
                [0.0867, -0.0867, 0.0850, -0.0850, 0.1109, -0.1109],
                [0.0117, 0.0117, 0.0117, 0.0117, -0.0768, -0.0768],
            ]
        )
        r_bT = position - CG[:, None]
        c, s = np.cos(np.deg2rad(48)), np.sin(np.deg2rad(48))
        direction = np.array(
            [[-c, -c, c, c, 0, 0], [s, -s, s, -s, 0, 0], [0, 0, 0, 0, 1, 1]]
        )
        return np.vstack((direction, np.cross(r_bT, direction, axis=0)))


class blueROV2Heavy(_ROV):
    """BlueROV2 Heavy with eight thrusters."""

    _file = "blueROV2Heavy.mat"

    def _thrusters(self, CG: Array) -> Array:
        return np.array(
            [
                [0.707, 0.707, -0.707, -0.707, 0, 0, 0, 0],
                [-0.707, 0.707, -0.707, 0.707, 0, 0, 0, 0],
                [0, 0, 0, 0, -1, 1, 1, -1],
                [0.06, -0.06, 0.06, -0.06, -0.218, -0.218, 0.218, 0.218],
                [0.06, -0.06, 0.06, -0.06, 0.120, -0.120, 0.120, -0.120],
                [-0.1888, 0.1888, 0.1888, -0.1888, 0, 0, 0, 0],
            ]
        )
