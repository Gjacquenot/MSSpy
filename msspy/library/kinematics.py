"""Kinematics functions ported from MSS ``LIBRARY/kinematics``.

Function names match the upstream MATLAB names so they are easy to trace.

Conventions:

- MATLAB row and column vectors are 1-D arrays.
- Multiple MATLAB outputs are returned as a tuple, in the same order.
- Angles are in radians, distances in metres.
- Quaternions are ``[eta, eps1, eps2, eps3]`` (scalar first).
- Euler angles use the zyx convention: roll ``phi``, pitch ``theta``, yaw ``psi``.
- Invalid input raises ``ValueError``.
"""

import numpy as np
from numpy.typing import ArrayLike, NDArray

Array = NDArray[np.float64]

# WGS-84 ellipsoid
_R_EQUATOR = 6378137.0
_R_POLAR = 6356752.314245
_FLATTENING = 1 / 298.257223563


def _vector(a: ArrayLike, size: int) -> Array:
    return np.asarray(a, dtype=float).reshape(size)


# --- Matrix and quaternion algebra -------------------------------------------


def Smtrx(a: ArrayLike) -> Array:
    """Return the 3x3 skew-symmetric matrix S(a), so that S(a) @ b == a x b."""
    a1, a2, a3 = _vector(a, 3)
    return np.array(
        [
            [0.0, -a3, a2],
            [a3, 0.0, -a1],
            [-a2, a1, 0.0],
        ]
    )


def vex(S: ArrayLike) -> Array:
    """Inverse of :func:`Smtrx`. ``S`` must be exactly skew-symmetric."""
    S = np.asarray(S, dtype=float)
    if S.shape != (3, 3) or not np.array_equal(S, -S.T):
        raise ValueError("The input is not a 3x3 skew-symmetric matrix")
    return np.array([S[2, 1], S[0, 2], S[1, 0]])


def Hmtrx(r: ArrayLike) -> Array:
    """Return the 6x6 system transformation matrix for the lever arm ``r``."""
    H = np.eye(6)
    H[:3, 3:] = Smtrx(r).T
    return H


def quatprod(q1: ArrayLike, q2: ArrayLike) -> Array:
    """Return the quaternion product q1 o q2."""
    q1 = _vector(q1, 4)
    q2 = _vector(q2, 4)
    eta1, eps1 = q1[0], q1[1:]
    eta2, eps2 = q2[0], q2[1:]
    return np.concatenate(
        (
            [eta1 * eta2 - eps1 @ eps2],
            eta2 * eps1 + eta1 * eps2 + np.cross(eps1, eps2),
        )
    )


# --- Angles and rotation matrices --------------------------------------------


def ssa(angle: ArrayLike, unit: str = "rad") -> Array:
    """Map an angle to [-pi, pi), or to [-180, 180) when ``unit`` is "deg"."""
    if unit == "rad":
        half_turn = np.pi
    elif unit == "deg":
        half_turn = 180.0
    else:
        raise ValueError(f"Invalid unit {unit!r}: must be 'deg' or 'rad'")
    return np.mod(np.asarray(angle, dtype=float) + half_turn, 2 * half_turn) - half_turn


def Rzyx(phi: float, theta: float, psi: float) -> Array:
    """Return the Euler angle rotation matrix from BODY to NED."""
    cphi, sphi = np.cos(phi), np.sin(phi)
    cth, sth = np.cos(theta), np.sin(theta)
    cpsi, spsi = np.cos(psi), np.sin(psi)
    return np.array(
        [
            [
                cpsi * cth,
                -spsi * cphi + cpsi * sth * sphi,
                spsi * sphi + cpsi * cphi * sth,
            ],
            [
                spsi * cth,
                cpsi * cphi + sphi * sth * spsi,
                -cpsi * sphi + sth * spsi * cphi,
            ],
            [-sth, cth * sphi, cth * cphi],
        ]
    )


def R2euler(R: ArrayLike) -> tuple[float, float, float]:
    """Return ``(phi, theta, psi)`` from a rotation matrix.

    ``theta`` is NaN if round-off puts ``|R[2, 0]|`` above 1 (MATLAB would
    return a complex number there).
    """
    R = np.asarray(R, dtype=float)
    phi = np.arctan2(R[2, 1], R[2, 2])
    theta = -np.arcsin(R[2, 0])
    psi = np.arctan2(R[1, 0], R[0, 0])
    return float(phi), float(theta), float(psi)


def Tzyx(phi: float, theta: float) -> Array:
    """Return the matrix T such that euler_rates == T @ body_angular_rates.

    As upstream, the singularity check only catches ``cos(theta)`` exactly zero;
    near +-90 degrees the entries are very large instead.
    """
    cphi, sphi = np.cos(phi), np.sin(phi)
    cth, sth = np.cos(theta), np.sin(theta)
    if cth == 0:
        raise ValueError("Tzyx is singular for theta = +-90 degrees")
    return np.array(
        [
            [1.0, sphi * sth / cth, cphi * sth / cth],
            [0.0, cphi, -sphi],
            [0.0, sphi / cth, cphi / cth],
        ]
    )


def eulerang(phi: float, theta: float, psi: float) -> tuple[Array, Array, Array]:
    """Return ``(J, J1, J2)`` with J1 = Rzyx, J2 = Tzyx and J = diag(J1, J2)."""
    J1 = Rzyx(phi, theta, psi)
    J2 = Tzyx(phi, theta)
    zero = np.zeros((3, 3))
    return np.block([[J1, zero], [zero, J2]]), J1, J2


def Rll(l: float, mu: float) -> Array:
    """Return the NED-to-ECEF rotation matrix at longitude ``l``, latitude ``mu``."""
    cl, sl = np.cos(l), np.sin(l)
    cmu, smu = np.cos(mu), np.sin(mu)
    return np.array(
        [
            [-cl * smu, -sl, -cl * cmu],
            [-sl * smu, cl, -sl * cmu],
            [cmu, 0.0, -smu],
        ]
    )


# --- Unit quaternions --------------------------------------------------------


def Rquat(q: ArrayLike) -> Array:
    """Return the rotation matrix of the unit quaternion ``q``."""
    q = _vector(q, 4)
    if abs(np.linalg.norm(q) - 1) > 1e-6:
        raise ValueError("norm(q) must be equal to 1")
    S = Smtrx(q[1:])
    return np.eye(3) + 2 * q[0] * S + 2 * S @ S


def Tquat(u: ArrayLike) -> Array:
    """Return the quaternion transformation matrix.

    With a quaternion (4 elements), return the 4x3 matrix Tq such that
    q_dot == Tq @ w. With angular rates ``w`` (3 elements), return the 4x4
    matrix Tw such that q_dot == Tw @ q.
    """
    u = np.asarray(u, dtype=float).ravel()
    if u.size == 4:
        eta, eps1, eps2, eps3 = u
        return 0.5 * np.array(
            [
                [-eps1, -eps2, -eps3],
                [eta, -eps3, eps2],
                [eps3, eta, -eps1],
                [-eps2, eps1, eta],
            ]
        )
    if u.size == 3:
        T = np.zeros((4, 4))
        T[0, 1:] = -u
        T[1:, 0] = u
        T[1:, 1:] = -Smtrx(u)
        return 0.5 * T
    raise ValueError(
        "Input must have 4 (unit quaternion) or 3 (angular rates) elements"
    )


def quatern(q: ArrayLike) -> tuple[Array, Array, Array]:
    """Return ``(J, J1, J2)`` with J1 = Rquat, J2 = Tquat and J = diag(J1, J2)."""
    q = _vector(q, 4)
    J1 = Rquat(q)
    J2 = Tquat(q)
    J = np.block([[J1, np.zeros((3, 3))], [np.zeros((4, 3)), J2]])
    return J, J1, J2


def euler2q(phi: float, theta: float, psi: float) -> Array:
    """Return the unit quaternion of the Euler angles."""
    cy, sy = np.cos(psi * 0.5), np.sin(psi * 0.5)
    cp, sp = np.cos(theta * 0.5), np.sin(theta * 0.5)
    cr, sr = np.cos(phi * 0.5), np.sin(phi * 0.5)
    q = np.array(
        [
            cy * cp * cr + sy * sp * sr,
            cy * cp * sr - sy * sp * cr,
            sy * cp * sr + cy * sp * cr,
            sy * cp * cr - cy * sp * sr,
        ]
    )
    # Upstream divides by the squared norm, which is 1 up to round-off.
    return q / (q @ q)


def q2euler(q: ArrayLike) -> tuple[float, float, float]:
    """Return ``(phi, theta, psi)`` of a quaternion, which is normalized first."""
    q = _vector(q, 4)
    R = Rquat(q / np.linalg.norm(q))
    R[2, 0] = np.clip(R[2, 0], -1.0, 1.0)
    return R2euler(R)


# --- Attitude estimation -----------------------------------------------------


def quest(W: ArrayLike, V: ArrayLike) -> tuple[Array, Array]:
    """Return ``(R, q)`` such that W = R @ V, using the QUEST algorithm.

    ``W`` and ``V`` are 3xN arrays holding one vector per column. The sign of
    ``q`` is arbitrary, since q and -q describe the same rotation.
    """
    W = np.asarray(W, dtype=float)
    V = np.asarray(V, dtype=float)
    weight = 1 / W.shape[1]
    B = weight * (W @ V.T)
    Z = weight * np.cross(W, V, axis=0).sum(axis=1)
    rho = np.trace(B)
    K = np.block([[B + B.T - rho * np.eye(3), Z[:, None]], [Z[None, :], rho]])
    _, eigenvectors = np.linalg.eigh(K)  # eigenvalues in ascending order
    qq = eigenvectors[:, -1]
    q = np.concatenate(([qq[3]], -qq[:3]))
    q /= np.linalg.norm(q)
    return Rquat(q), q


def quest6dof(
    y: ArrayLike, mb: ArrayLike, rcamera: ArrayLike
) -> tuple[Array, Array, Array]:
    """Return ``(eta, q, R)`` from the measured positions of three markers.

    ``y`` holds the three measured NED positions and ``mb`` the three BODY
    marker positions, each stacked into 9 elements. ``eta`` is
    ``[x, y, z, phi, theta, psi]``.
    """
    y = _vector(y, 9).reshape(3, 3).T  # one marker per column
    mb = _vector(mb, 9).reshape(3, 3).T
    pairs = ([0, 1, 0], [2, 2, 1])
    R, q = quest(y[:, pairs[0]] - y[:, pairs[1]], mb[:, pairs[0]] - mb[:, pairs[1]])
    position = _vector(rcamera, 3) + (y.sum(axis=1) - R @ mb.sum(axis=1)) / 3
    return np.concatenate((position, q2euler(q))), q, R


# --- Geodetic coordinates ----------------------------------------------------


def llh2ecef(l: float, mu: float, h: float) -> tuple[float, float, float]:
    """Return ECEF ``(x, y, z)`` from longitude, latitude and height (WGS-84)."""
    e2 = 1 - (_R_POLAR / _R_EQUATOR) ** 2
    N = _R_EQUATOR / np.sqrt(1 - e2 * np.sin(mu) ** 2)
    x = (N + h) * np.cos(mu) * np.cos(l)
    y = (N + h) * np.cos(mu) * np.sin(l)
    z = (N * (1 - e2) + h) * np.sin(mu)
    return float(x), float(y), float(z)


def ecef2llh(x: float, y: float, z: float) -> tuple[float, float, float]:
    """Return longitude, latitude and height ``(l, mu, h)`` from ECEF (WGS-84)."""
    e2 = 1 - (_R_POLAR / _R_EQUATOR) ** 2

    def radius(t: float) -> float:
        """Prime vertical radius of curvature for t = tan(mu)."""
        c2 = 1 / (1 + t**2)
        s2 = t**2 / (1 + t**2)
        return _R_EQUATOR**2 / np.sqrt(_R_EQUATOR**2 * c2 + _R_POLAR**2 * s2)

    l = np.arctan2(y, x)
    p = np.sqrt(x**2 + y**2)
    if p < 1e-8:  # at a pole
        return float(l), float(np.sign(z) * np.pi / 2), float(abs(z) - _R_POLAR)

    # Fixed-point iteration on t = tan(mu)
    t = (z / p) / (1 - e2)
    for _ in range(20):
        N = radius(t)
        h = p * np.sqrt(1 + t**2) - N
        previous, t = t, (z / p) / (1 - e2 * N / (N + h))
        if abs(t - previous) <= 1e-10:
            break
    h = p * np.sqrt(1 + t**2) - radius(t)
    return float(l), float(np.arctan(t)), float(h)


def _flat_earth_radii(mu0: float) -> tuple[float, float]:
    e2 = 2 * _FLATTENING - _FLATTENING**2
    Rn = _R_EQUATOR / np.sqrt(1 - e2 * np.sin(mu0) ** 2)
    Rm = Rn * ((1 - e2) / (1 - e2 * np.sin(mu0) ** 2))
    return Rn, Rm


def flat2llh(
    xn: float, yn: float, zn: float, l0: float, mu0: float, h_ref: float
) -> tuple[float, float, float]:
    """Return ``(l, mu, h)`` from flat-Earth NED coordinates around (l0, mu0)."""
    Rn, Rm = _flat_earth_radii(mu0)
    mu = mu0 + xn / (Rm + h_ref)
    l = ssa(l0 + yn / ((Rn + h_ref) * np.cos(mu0)))
    return float(l), float(mu), float(h_ref - zn)


def llh2flat(
    l: float, mu: float, h: float, l0: float, mu0: float, h_ref: float
) -> tuple[float, float, float]:
    """Return flat-Earth NED ``(xn, yn, zn)`` around the origin (l0, mu0).

    As upstream, ``l - l0`` is not wrapped, so ``yn`` is wrong when the point and
    the origin are on opposite sides of the +-180 degree meridian.
    """
    Rn, Rm = _flat_earth_radii(mu0)
    xn = (mu - mu0) * (Rm + h_ref)
    yn = (l - l0) * ((Rn + h_ref) * np.cos(mu0))
    return float(xn), float(yn), float(h_ref - h)
