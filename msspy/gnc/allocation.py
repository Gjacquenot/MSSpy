"""Control allocation ported from MSS ``GNC``."""

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..library.numerical_methods import invQR

Array = NDArray[np.float64]


def allocPseudoinverse(
    K: ArrayLike, T: ArrayLike, W: ArrayLike, tau: ArrayLike
) -> Array:
    """Unconstrained weighted pseudo-inverse allocation of ``tau``.

    MATLAB documentation
    --------------------
    From ``GNC/allocPseudoinverse.m``:

    The function u = allocPseudoinverse(K,T,W,tau) performs unconstrained
    control allocation by distributing a generalized force vector to inputs
    while minimizing force.

    The relationship tau = T * K * u, where 'tau' is a generalized force vector
    (dimension n), is used to distribute these forces to the input vector 'u'
    (dimension r, where r >= n). The function minimizes the force f = K * u.
    The unconstrained solution is (Fossen 2027, Section 11.2.2)

      u = Kinv * Winv * T' * invQR(T * Winv * T')

    where Winv = diag(1 ./ diag(W)) and Kinv = diag(1 ./ diag(K)). The optimal
    solution exists if the matrix product T * Winv * T' is non-singular.
    The matrix inverse is computed using the QR decomposition method. QR
    decomposition is preferred in this case due to its numerical stability
    over other methods, particularly for thruster configuration matrices that
    may not be perfectly conditioned.

    Note: The control inputs can also be quadratic function u = abs(n) * n.

    Inputs:
      K: rxr diagonal matrix of force coefficients
      T: nxr constant thruster configuration matrix
      W: rxr diagonal matrix weighting (prizing) the different control forces
         f = K * u

    Outputs:
      u: control inputs

    The thruster configuration matrix T can be computed using thrConfig.m.
    For instance, a ship with one tunnel thruster and one main propeller with
    thruster locations l_x = [lx_1, lx_2] and l_y = [ly_1, ly_2] gives

       T = thrConfig( {'T', 'M'}, l_x, l_y)

    Original author: Thor I. Fossen
    Date:      2001-11-03
    Revisions:
      2024-07-31 : Improved numerical accuracy by replacing inv(T * Winv * T')
                   with invQR(T * Winv * T')
    """
    K, T, W = (np.asarray(m, dtype=float) for m in (K, T, W))
    tau = np.asarray(tau, dtype=float).ravel()
    for name, m in (("W", W), ("K", K)):
        if np.linalg.det(m) == 0 or not np.array_equal(m, np.diag(np.diag(m))):
            raise ValueError(f"{name} must be a positive diagonal matrix")
    Winv = np.diag(1 / np.diag(W))
    Kinv = np.diag(1 / np.diag(K))
    return Kinv @ Winv @ T.T @ invQR(T @ Winv @ T.T) @ tau
