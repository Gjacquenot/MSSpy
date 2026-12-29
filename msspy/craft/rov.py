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
    """BlueROV2 with six thrusters.

    MATLAB documentation
    --------------------
    From ``CRAFT/ROV/models/blueROV2.m``:

    blueROV2  Unified 6-DOF seakeeping and maneuvering model for BlueROV2.

    [xdot, vessel, B] = blueROV2(x, tau_ext, Vc, betaVc, vD_c, w0_spectrum)
      x = [u v w p q r north east down phi theta psi]' is the state in
          forward-starboard-down body axes and NED coordinates (SI units).
      tau_ext = [X Y Z K M N]' contains the applied forces and moments at CG
          (N, N m), including control, first-order waves, and mean wave drift.
      Vc, betaVc, vD_c specify horizontal current speed (m/s), NED azimuth
          (rad), and positive-down vertical current velocity (m/s).
      w0_spectrum is the PM frequency parameter (rad/s) used for the
          power-based reduction. It defaults to 1 rad/s if omitted or empty.
      B maps six signed thruster forces (N) to the applied wrench at CG.
          Thrusters 1, 3, and 5 are starboard, and 2, 4, and 6 are port.
          The pairs are front horizontal, rear horizontal, and vertical.

    The MSS-Capytaine export uses hydrodynamic_reference = 'CG'.
    The viscous-damping inputs come from the MAT-file. The equivalent matrices
    are cached and recomputed when w0_spectrum changes. Run "clear blueROV2"
    to reload an updated MAT-file.

      eta_dot = J(eta) * nu
      M * nu_r_dot + (CRB + CA + D(nu_r)) * nu_r + g(eta) = tau_ext

    Weight and buoyancy are computed separately from mass and displaced volume.
    SIMblueROV2 evaluates the wave RAOs and applies the loads through tau_ext.

    References:
      T. I. Fossen (2025). Maneuvering Coefficient Estimation from Frequency-
      Dependent Added Mass and Damping: A Power-Based Approach. Ocean
      Engineering, 341, 122494.
      T. I. Fossen (2027). Handbook of Marine Craft Hydrodynamics and Motion
      Control, 3rd ed., John Wiley & Sons Ltd.

    Original author: Thor I. Fossen
    Date:      2026-12-02
    """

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
    """BlueROV2 Heavy with eight thrusters.

    MATLAB documentation
    --------------------
    From ``CRAFT/ROV/models/blueROV2Heavy.m``:

    blueROV2Heavy  Unified 6-DOF seakeeping and maneuvering model for BlueROV2 Heavy.

    [xdot, vessel, B] = blueROV2Heavy(x, tau_ext, Vc, betaVc, vD_c, w0_spectrum)
      x = [u v w p q r north east down phi theta psi]' is the state in
          forward-starboard-down body axes and NED coordinates (SI units).
      tau_ext = [X Y Z K M N]' contains the applied forces and moments at CG
          (N, N m), including control, first-order waves, and mean wave drift.
      Vc, betaVc, vD_c specify horizontal current speed (m/s), NED azimuth
          (rad), and positive-down vertical current velocity (m/s).
      w0_spectrum is the PM frequency parameter (rad/s) used for the
          power-based reduction. It defaults to 1 rad/s if omitted or empty.
      B is the 6-by-8 thruster configuration matrix in Skaldebo et al. (2023),
          Eq. (24), referenced to CG. Columns 1:4 are horizontal thrusters and
          columns 5:8 are vertical thrusters. The paper's numbering and signed
          thrust directions are retained, including vertical signs [-1 1 1 -1].

    The MSS-Capytaine export uses hydrodynamic_reference = 'CG'.
    The viscous-damping inputs come from the MAT-file. The equivalent matrices
    are cached and recomputed when w0_spectrum changes. Run "clear blueROV2Heavy"
    to reload an updated MAT-file.

      eta_dot = J(eta) * nu
      M * nu_r_dot + (CRB + CA + D(nu_r)) * nu_r + g(eta) = tau_ext

    Weight and buoyancy are computed separately from mass and displaced volume.
    SIMblueROV2Heavy evaluates the wave RAOs and applies the loads through tau_ext.

    References:
      M. Skaldebo, H. B. Amundsen, B. Su, and E. Kelasidi (2023). Modeling of
      Remotely Operated Vehicle (ROV) Operations for Aquaculture. IEEE ICMA,
      pp. 705-712. https://doi.org/10.1109/ICMA57826.2023.10215600
      T. I. Fossen (2025). Maneuvering Coefficient Estimation from Frequency-
      Dependent Added Mass and Damping: A Power-Based Approach. Ocean
      Engineering, 341, 122494.
      T. I. Fossen (2027). Handbook of Marine Craft Hydrodynamics and Motion
      Control, 3rd ed., John Wiley & Sons Ltd.

    Original author: Thor I. Fossen
    Date:      2026-12-03
    """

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
