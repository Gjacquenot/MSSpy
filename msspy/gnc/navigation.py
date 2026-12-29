"""Navigation filters ported from MSS ``GNC``."""

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..library.kinematics import ssa

Array = NDArray[np.float64]


class EKF_5states:
    """Extended Kalman filter estimating SOG and COG from position measurements.

    The state is position (2), speed over ground, course over ground and course
    rate. Create a new object to reset it (MATLAB's ``clear``).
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
