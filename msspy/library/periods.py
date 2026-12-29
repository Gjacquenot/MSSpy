"""Natural periods of a floating vessel, MSS ``LIBRARY/modeling/vesselPeriods.m``."""

from collections.abc import Callable
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.interpolate import PchipInterpolator
from scipy.linalg import eig, eigh
from scipy.optimize import brentq

Array = NDArray[np.float64]


def _generalized_eig(C: Array, M: Array) -> tuple[Array, Array]:
    """``eig(C, M)`` with the eigenvector scaling of MATLAB.

    The scaling matters because modes are selected by the size of one component.
    """
    if np.array_equal(C, C.T) and np.array_equal(M, M.T):
        try:
            return eigh(C, M)  # M-orthonormal eigenvectors
        except np.linalg.LinAlgError:
            pass  # M is not positive definite
    lam, V = eig(C, M)
    return lam.real, V / np.max(np.abs(V.real) + np.abs(V.imag), axis=0)


def vesselPeriods(
    w: ArrayLike,
    MRB: ArrayLike,
    Aw: ArrayLike,
    Bw: ArrayLike,
    C: ArrayLike,
    method: str = "decoupled",
) -> tuple[Array, Array, Array, Array]:
    """Return ``(T, zeta, omega_d, omega_n)`` in heave, roll and pitch.

    ``Aw`` and ``Bw`` are (6, 6, n) arrays at the frequencies ``w``, and ``C``
    the 6x6 restoring matrix. ``method`` is "decoupled" or "coupled". The table
    printed by the MATLAB ``verbose`` option is left out.

    MATLAB documentation
    --------------------
    From ``LIBRARY/modeling/vesselPeriods.m``:

    [T,zeta,omega_d,omega_n] = vesselPeriods(w,MRB,Aw,Bw,C,method,verbose)
    computes the heave, roll, and pitch periods from frequency-dependent
    hydrodynamic data. Additionally, the undamped natural frequencies
    omega_n (rad/s), relative damping ratios zeta (-), and damped natural
    frequencies omega_d (rad/s) are computed from frequency-dependent added
    mass and damping data.

    Two formulations are supported:

      1) Decoupled formulation ('decoupled'):
         Each DOF is treated independently by solving the scalar implicit equation

            f_i(omega_n) = omega_n^2 * ( MRB(ii) + Aii(omega_n) ) - C(ii) = 0

         where Aii(omega) is obtained by interpolation of Aw(ii,ii,:) at omega.
         The damping ratio is then computed as

            zeta_i = Bii(omega_n) / ( 2*omega_n*( MRB(ii) + Aii(omega_n) ) )

         and the damped natural frequency and period follow as

            omega_d,i = omega_n,i * sqrt(1 - zeta_i^2)
            T_i = 2*pi/omega_d,i

      2) Coupled 6-DOF formulation ('coupled'):
         The coupled undamped natural frequencies are obtained from the frequency-
         dependent generalized eigenvalue problem

            G x = lambda(omega) M(omega) x,   lambda = omega_n^2
            M(omega) = MRB + A(omega),        G = C

         where A(omega) is interpolated from Aw(:,:,k) at omega. For each selected
         mode (heave/roll/pitch), the constraint is enforced using a scalar
         root-finding method (fzero) on

            g(omega) = omega^2 - lambda_sel(omega) = 0

         where lambda_sel(omega) is the eigenvalue selected by modal participation
         in the requested DOF (3,4,5).

         Damping ratios are computed a posteriori at omega = omega_n using modal
         (Rayleigh-quotient) quantities:

            m_i = x_i' M(omega_n) x_i
            k_i = x_i' G x_i
            b_i = x_i' B(omega_n) x_i

            zeta_i = b_i / (2*sqrt(k_i*m_i))
            omega_d,i = omega_n,i * sqrt(1 - zeta_i^2)
            T_i = 2*pi/omega_d,i

    INPUTS:
      w       [N x 1]  frequency grid (rad/s), strictly increasing. The MSS
                      infinity marker at 10 is excluded internally together
                      with its Aw/Bw slices; a genuine zero sample is retained.
      MRB     [6 x 6]  rigid-body mass/inertia matrix
      Aw      [6 x 6 x N] added mass matrices on grid w
      Bw      [6 x 6 x N] damping matrices on grid w (radiation + optional viscous)
      C       [6 x 6]  restoring matrix (hydrostatic + optional Kp)
      method  char     'decoupled' or 'coupled'
      verbose logical  if true, print a small results table

    OUTPUTS (for DOFs 3,4,5 in this order):
      T       [1 x 3]  periods (s) based on damped natural frequencies
      zeta    [1 x 3]  relative damping ratios (-)
      omega_d [1 x 3]  damped natural frequencies (rad/s)
      omega_n [1 x 3]  undamped natural frequencies (rad/s)

    Reference:
      T. I. Fossen (2027). Handbook of Marine Craft Hydrodynamics and Motion
      Control, 3rd ed., Wiley, Sec. 4.3.

    See also: fzero, eig, interp1, Hmtrx

    Original author: Thor I. Fossen
    Date: 2026-02-13
    Revisions: 2026-10-27 Exclude the infinite-frequency marker from
              interpolation and the natural-frequency search interval.
      2026-10-29 Name the damped-frequency output and column omega_d.
                 Preserve the output order and undamped name omega_n.
    """
    w = np.asarray(w, dtype=float).ravel()
    MRB, C = np.asarray(MRB, dtype=float), np.asarray(C, dtype=float)
    Aw, Bw = np.asarray(Aw, dtype=float), np.asarray(Bw, dtype=float)
    if Aw.ndim != 3 or Aw.shape[2] != w.size or Bw.shape != Aw.shape:
        raise ValueError("Aw and Bw must have one matrix for each entry in w")
    keep = np.isfinite(w) & (np.abs(w - 10) >= 10 * np.spacing(10.0))
    w, Aw, Bw = w[keep], Aw[:, :, keep], Bw[:, :, keep]
    if w.size < 2 or np.any(w < 0) or np.any(np.diff(w) <= 0):
        raise ValueError("At least two increasing, nonnegative frequencies are needed")
    if method.lower() not in ("decoupled", "coupled"):
        raise ValueError("method must be 'decoupled' or 'coupled'")
    A_of, B_of = (PchipInterpolator(w, X, axis=2, extrapolate=True) for X in (Aw, Bw))

    def root(function: Callable[..., Any]) -> float:
        return brentq(function, w[0], w[-1], xtol=1e-15, rtol=4 * np.finfo(float).eps)

    def mode(om: float, dof: int) -> tuple[float, Array]:
        """Eigenvalue and eigenvector with the largest participation of ``dof``."""
        lam, V = _generalized_eig(C, MRB + A_of(om))
        valid = np.flatnonzero(np.isfinite(lam) & (lam > 1e-9))
        if not valid.size:
            raise ValueError("No positive eigenvalues in the coupled eigenproblem")
        i = valid[np.argmax(np.abs(V[dof, valid]))]
        return lam[i], V[:, i]

    T, zeta, omega_d, omega_n = (np.zeros(3) for _ in range(4))
    for k, dof in enumerate((2, 3, 4)):
        if method.lower() == "decoupled":
            omega_n[k] = root(
                lambda om, i=dof: om**2 * (MRB[i, i] + A_of(om)[i, i]) - C[i, i]
            )
            meq = MRB[dof, dof] + A_of(omega_n[k])[dof, dof]
            zeta[k] = B_of(omega_n[k])[dof, dof] / (2 * omega_n[k] * meq)
        else:
            omega_n[k] = root(lambda om, i=dof: om**2 - mode(om, i)[0])
            x = mode(omega_n[k], dof)[1]
            x = x / max(np.linalg.norm(x), np.finfo(float).eps)
            modal = [
                np.real(x.conj() @ X @ x)
                for X in (MRB + A_of(omega_n[k]), C, B_of(omega_n[k]))
            ]
            zeta[k] = modal[2] / (2 * np.sqrt(modal[1] * modal[0]))
        omega_d[k] = omega_n[k] * np.sqrt(max(0, 1 - zeta[k] ** 2))
        T[k] = 2 * np.pi / omega_d[k]
    return T, zeta, omega_d, omega_n
