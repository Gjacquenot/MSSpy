"""Navigation filters ported from MSS ``GNC``."""

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..library.kinematics import ssa

Array = NDArray[np.float64]


class EKF_5states:
    """Extended Kalman filter estimating SOG and COG from position measurements.

    The state is position (2), speed over ground, course over ground and course
    rate. Create a new object to reset it (MATLAB's ``clear``).

    MATLAB documentation
    --------------------
    From ``GNC/EKF_5states.m``:

    This function estimates the Speed Over Ground (SOG), Course Over Ground
    (COG), and course rate from GNSS positions measurements (xn[k], yn[k])
    expressed in NED or latitude-longitude (mu[k], l[k]) using the 5-state
    discrete-time extended Kalman filter (EKF). The output is the next-step
    prior estimate x_prd[k+1], including positions (x, y), SOG (U_g),
    COG (chi), and course rate (omega_chi). Call at the end of the loop with
    measurements from sample k, then use the result at sample k+1.
    The EKF discrete-time state-space
    model is (Fossen and Fossen, 2021):

      x[k+1] = x[k] + h * U[k] * cos(chi[k])
      y[k+1] = y[k] + h * U[k] * sin(chi[k])
      U[k+1] = U[k] + h * ( -alpha_1 * U[k] + w_1[k] )
      chi[k+1] = chi[k] + h * omega_chi[k]
      omega_chi[k+1] = omega_chi[k] + h * ( -alpha_2 * omega_chi[k] + w_2[k] )

      y_1[k] = x[k] + v_1[k]
      y_2[k] = y[k] + v_2[k]

    The script calling EKF_5states.m should include the command:

      clear LOSchi EKF_5states

    to clear the persistent variables x_prd_persistent, P_prd, and count.

    Examples:
      x_prd = EKF_5states(x, y, h, Z, 'NED', Qd, Rd)
      x_prd = EKF_5states(x, y, h, Z, 'NED', Qd, Rd, alpha_1, alpha_2, x_prd_init)
    where x_prd = [x, y, U, chi, omega_chi]

      x_prd = EKF_5states(mu, l, h, Z, 'LL', Qd, Rd)
      x_prd = EKF_5states(mu, l, h, Z, 'LL', Qd, Rd, alpha_1, alpha_2, x_prd_init)
    where x_prd = [mu, l, U, chi, omega_chi]

    Inputs:
     position1, position2: North-East positions (m) or Latitude-Longitude (rad)
     h:         Sampling time (s)
     Z:         Position measurement frequency (Z times slower). Must be integer
     frame:     'NED' (North-East-Down) or 'LL' (Latitude-Longitude)
     Qd:        2x2 covariance of sampled process noise w[k]; Ed includes h
     Rd:        EKF 2x2 position measurement covariance matrix
     alpha_1:   (Optionally), Singer constant, speed
     alpha_2:   (Optionally), Singer constant, course rate
     x_prd_init: (Optionally), Initial predicted state vector x_prd_persistent

    See exOtterEKF.m and SIMmariner.m for case studies using EKF_5states.m to
    estimate the COG, SOG, and course rate.

    References:
      S. Fossen and T. I. Fossen (2021). Five-state Extended Kalman Filter for
        Estimation of Speed Over Ground (SOG), Course Over Ground (COG) and
        Course Rate of Unmanned Surface Vehicles (USVs): Experimental Results.
        Sensors 21(23).

    Original author: Thor I. Fossen
    Date:     2021-07-25
    Revisions:
      2024-07-27 - Added optional initial state vector x_prd_init.
      2026-11-01 - Include WGS-84 curvature-radius derivatives in the LL
                   Jacobian and allow separate optional Singer constants.
                   Return the next-step prediction, consistently with MSS INS
                   functions, and clarify sampled-noise covariance.
    """

    def __init__(self) -> None:
        self.x_prd = None
        self.P_prd = np.eye(5)
        self.count = 1

    def __call__(
        self,
        position1: float,
        position2: float,
        h: float,
        Z: int,
        frame: str,
        Qd: ArrayLike,
        Rd: ArrayLike,
        alpha_1: float = 0.01,
        alpha_2: float = 0.1,
        x_prd_init: ArrayLike | None = None,
    ) -> Array:
        """Return the predicted state.

        ``frame`` is "NED" for (north, east) positions or "LL" for (latitude,
        longitude). Measurements are used once every ``Z`` calls.
        """
        if frame not in ("NED", "LL"):
            raise ValueError("frame must be 'NED' or 'LL'")
        if self.x_prd is None:
            if x_prd_init is None:
                self.x_prd = np.array([position1, position2, 0, 0, 0], dtype=float)
            else:
                self.x_prd = np.asarray(x_prd_init, dtype=float).ravel()

        I5 = np.eye(5)
        Cd = np.eye(2, 5)
        Ed = h * np.array([[0, 0], [0, 0], [1, 0], [0, 0], [0, 1]], dtype=float)

        if self.count == 1:  # correct with a new measurement
            y = np.array([position1, position2], dtype=float)
            S = Cd @ self.P_prd @ Cd.T + Rd
            K = np.linalg.solve(S.T, Cd @ self.P_prd.T).T
            IKC = I5 - K @ Cd
            P_hat = IKC @ self.P_prd @ IKC.T + K @ Rd @ K.T
            innovation = y - Cd @ self.x_prd
            if frame == "LL":
                innovation = ssa(innovation)
            x_hat = self.x_prd + K @ innovation
            self.count = Z
        else:
            x_hat, P_hat = self.x_prd, self.P_prd
            self.count -= 1

        lat, _, U, chi, omega = x_hat
        c, s = np.cos(chi), np.sin(chi)
        J = np.zeros((5, 5))  # Jacobian of f
        J[2, 2] = -alpha_1
        J[3, 4] = 1
        J[4, 4] = -alpha_2
        if frame == "NED":
            north_rate, east_rate = U * c, U * s
            J[0, 2:4] = c, -U * s
            J[1, 2:4] = s, U * c
        else:
            f = 1 / 298.257223563
            e2 = 2 * f - f**2
            denominator = 1 - e2 * np.sin(lat) ** 2
            Rn = 6378137 / np.sqrt(denominator)
            Rm = Rn * ((1 - e2) / denominator)
            dlogRn = e2 * np.sin(lat) * np.cos(lat) / denominator
            north_rate = U * c / Rm
            east_rate = U * s / (Rn * np.cos(lat))
            J[0, 0] = -3 * dlogRn / Rm * U * c
            J[0, 2:4] = c / Rm, -U * s / Rm
            J[1, 0] = (np.tan(lat) - dlogRn) / (Rn * np.cos(lat)) * U * s
            J[1, 2:4] = s / (Rn * np.cos(lat)), U * c / (Rn * np.cos(lat))

        derivative = np.array(
            [north_rate, east_rate, -alpha_1 * U, omega, -alpha_2 * omega]
        )
        Ad = I5 + h * J
        self.x_prd = x_hat + h * derivative
        self.P_prd = Ad @ P_hat @ Ad.T + Ed @ Qd @ Ed.T
        return self.x_prd
