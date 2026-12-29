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
    """Return the 3x3 skew-symmetric matrix S(a), so that S(a) @ b == a x b.

    MATLAB documentation
    --------------------
    From ``LIBRARY/kinematics/Smtrx.m``:

    S = Smtrx(a) computes the 3x3 vector skew-symmetric matrix S(a) = -S(a)'.
    The cross product satisfies: a x b = S(a)b. The inverse can be computed
    as: vex(S(a)) = a

    Original author: Thor I. Fossen
    Date:     14th June 2001
    Revisions:
      6th August 2011 - Updated description
    """
    a1, a2, a3 = _vector(a, 3)
    return np.array(
        [
            [0.0, -a3, a2],
            [a3, 0.0, -a1],
            [-a2, a1, 0.0],
        ]
    )


def vex(S: ArrayLike) -> Array:
    """Inverse of :func:`Smtrx`. ``S`` must be exactly skew-symmetric.

    MATLAB documentation
    --------------------
    From ``LIBRARY/kinematics/vex.m``:

    a = vex(S) computes a = vex(S(a)) where S is a skew-symmetric matrix:

    S = [    0  -a(3)   a(2)
           a(3)     0  -a(1)
          -a(2)   a(1)   0 ];

    See also: S = Smtrx(a)

    Original author: Thor I. Fossen
    Date:     14th June 2001
    Revisions:
      21 April 2019 - minor updates
    """
    S = np.asarray(S, dtype=float)
    if S.shape != (3, 3) or not np.array_equal(S, -S.T):
        raise ValueError("The input is not a 3x3 skew-symmetric matrix")
    return np.array([S[2, 1], S[0, 2], S[1, 0]])


def Hmtrx(r: ArrayLike) -> Array:
    """Return the 6x6 system transformation matrix for the lever arm ``r``.

    MATLAB documentation
    --------------------
    From ``LIBRARY/kinematics/Hmtrx.m``:

    H = HMTRX(r) computes the 6x6 system transformation matrix

    S = Smtrx(r);
    H = [eye(3)     S'
         zeros(3,3) eye(3) ];       Property: inv(H(r)) = H(-r)

    For r pointing from CO to a body-fixed point P, nu_P = H * nu_CO,
    tau_CO = H' * tau_P, and M_CO = H' * M_P * H.
    The NED position shifts as p_P = p_CO + Rzyx(phi,theta,psi) * r(:).

    Original author: Thor I. Fossen
    Date:      2001-06-14
    Revisions:
    """
    H = np.eye(6)
    H[:3, 3:] = Smtrx(r).T
    return H


def quatprod(q1: ArrayLike, q2: ArrayLike) -> Array:
    """Return the quaternion product q1 o q2.

    MATLAB documentation
    --------------------
    From ``LIBRARY/kinematics/quatprod.m``:

    This function calculates the quaternion product q = q1 o q2 of two
    unit quaternions q1 and q2. The quaternions are assumed to be in the
    scalar-first format, where the first element is the real part, and the
    remaining three elements are the imaginary parts.

    Original author: Thor I. Fossen
    Date: 2010-09-10
    Revisions:
    """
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
    """Map an angle to [-pi, pi), or to [-180, 180) when ``unit`` is "deg".

    MATLAB documentation
    --------------------
    From ``LIBRARY/kinematics/ssa.m``:

    SSA maps an angle to its smallest signed (principal) value.

    Examples:
      angle = ssa(angle)       maps an angle in rad to [-pi, pi)
      angle = ssa(angle,'deg') maps an angle in deg to [-180, 180)

    In feedback control systems and state estimators, angular differences
    should be mapped to [-pi, pi) or [-180, 180) to obtain the shortest
    signed angular difference and avoid artificial 2*pi or 360-deg jumps
    in feedback errors and innovations.

    Note that in some languages (C, C++, C#, JavaScript), the remainder
    operator may return a value with the same sign as the dividend.
    In this case, use a modulo function defined by

      mod(x,y) = x - floor(x/y) * y

    For the Unity game engine, use Mathf.DeltaAngle.

    Original author: Thor I. Fossen
    Date:       2018-09-21
    Revisions:
      2020-03-04  Default rad, optional argument for degrees.
      2024-12-04  Allow rad as optional argument. Throw error for invalid
                  unit. Original author: Tor Børve Rasmussen.
    """
    if unit == "rad":
        half_turn = np.pi
    elif unit == "deg":
        half_turn = 180.0
    else:
        raise ValueError(f"Invalid unit {unit!r}: must be 'deg' or 'rad'")
    return np.mod(np.asarray(angle, dtype=float) + half_turn, 2 * half_turn) - half_turn


def Rzyx(phi: float, theta: float, psi: float) -> Array:
    """Return the Euler angle rotation matrix from BODY to NED.

    MATLAB documentation
    --------------------
    From ``LIBRARY/kinematics/Rzyx.m``:

    R = Rzyx(phi,theta,psi) computes the Euler angle rotation matrix R
    in SO(3) using the zyx convention

    Original author: Thor I. Fossen
    Date:     14th June 2001
    Revisions:
    """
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

    MATLAB documentation
    --------------------
    From ``LIBRARY/kinematics/R2euler.m``:

    [phi,theta,psi] = R2EULER(R) computes the Euler angles from the
    the rotation matrix S

    Original author: Thor I. Fossen
    Date:     14th June 2001
    Revisions:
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

    MATLAB documentation
    --------------------
    From ``LIBRARY/kinematics/Tzyx.m``:

    T = Tzyx(phi,theta) computes the Euler angle transformation
    matrix T for attitude using the zyx convention.

    Original author: Thor I. Fossen
    Date:     4th August 2011
    Revisions:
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
    """Return ``(J, J1, J2)`` with J1 = Rzyx, J2 = Tzyx and J = diag(J1, J2).

    MATLAB documentation
    --------------------
    From ``LIBRARY/kinematics/eulerang.m``:

    [J,Rzyx,Tzyx] = eulerang(phi,theta,psi) computes the Euler angle
    transformation matrix

     J = [ Rzyx     0
              0  Tzyx ]

    where J1 = Rzyx and J2 = Tzyx, see Rzyx.m and Tzyx.m.

    Original author: Thor I. Fossen
    Date:      14 Jun 2001
    Revisions: 08 May 2021  - added calls to Rzyx and Tzyx
    """
    J1 = Rzyx(phi, theta, psi)
    J2 = Tzyx(phi, theta)
    zero = np.zeros((3, 3))
    return np.block([[J1, zero], [zero, J2]]), J1, J2


def Rll(l: float, mu: float) -> Array:
    """Return the NED-to-ECEF rotation matrix at longitude ``l``, latitude ``mu``.

    MATLAB documentation
    --------------------
    From ``LIBRARY/kinematics/Rll.m``:

    R = Rll(l,mu) computes the Euler angle rotation matrix Rll
    between ECEF and NED (l = longitude, mu = latitude)

    Original author: Thor I. Fossen
    Date:     14th June 2001
    Revisions:
    """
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
    """Return the rotation matrix of the unit quaternion ``q``.

    MATLAB documentation
    --------------------
    From ``LIBRARY/kinematics/Rquat.m``:

    R = Rquat(q) computes the quaternion rotation matrix R in SO(3)
    for q = [eta eps1 eps2 eps3]

    Original author: Thor I. Fossen
    Date:      14th June 2001
    Revisions:
      6 October 2001 - eta as first element in q
    """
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

    MATLAB documentation
    --------------------
    From ``LIBRARY/kinematics/Tquat.m``:

    Tq = Tquat(q) computes the quaternion transformation matrix Tq of
      dimension 4 x 3 for attitude such that q_dot = Tq * w
    Tw = Tquat(w) computes the quaternion transformation matrix Tw of
      dimension 4 x 4 for attitude such that q_dot = Tw * q

    The standard input is the unit quaternion q = [ eta eps1 eps2 eps3 ]' of
    dimension 4. If the angular rates w ≈ [ p q r ]' of dimension 3 are used
    as input, the alternative matrix Tw is returned.

    Original author: Thor I. Fossen
    Date:      10 Sep 2010 - core algorithm   q_dot = Tquat(q) w
    Revisions:
      13 Dec 2021 - added option for q_dot = Tquat(w) q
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
    """Return ``(J, J1, J2)`` with J1 = Rquat, J2 = Tquat and J = diag(J1, J2).

    MATLAB documentation
    --------------------
    From ``LIBRARY/kinematics/quatern.m``:

    [J, Rq, Tq] = quatern(q) computes the quaternion transformation matrices.

     J = [ Rq     0
              0  Tq ]

    where J1 = Rq and J2 = Tq, see Rquat.m and Tquat.m.

    Original author: Thor I. Fossen
    Date:      14 Jun 2001
    Revisions:
      07 May 2022  - Added calls to Rquat and Tquat
    """
    q = _vector(q, 4)
    J1 = Rquat(q)
    J2 = Tquat(q)
    J = np.block([[J1, np.zeros((3, 3))], [np.zeros((4, 3)), J2]])
    return J, J1, J2


def euler2q(phi: float, theta: float, psi: float) -> Array:
    """Return the unit quaternion of the Euler angles.

    MATLAB documentation
    --------------------
    From ``LIBRARY/kinematics/euler2q.m``:

    q = EULER2Q(phi,theta,psi) computes the unit quaternions q = [eta eps1 eps2 eps3]
    from Euler angles phi, theta and psi

    Original author: Thor I. Fossen
    Date:      8th June 2000
    Revisions: 6 October 2001, T I. Fossen - eta as first element in q
               16 April 2019, T. I. Fossen - replaced Sheppard with NASA algorithm

    NASA Mission Planning and Analysis Division. "Euler Angles, Quaternions,
    and Transformation Matrices" (PDF). NASA. Retrieved 12 January 2013.
    """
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
    """Return ``(phi, theta, psi)`` of a quaternion, which is normalized first.

    MATLAB documentation
    --------------------
    From ``LIBRARY/kinematics/q2euler.m``:

    [phi,theta,psi] = q2euler(q) computes the Euler angles from the unit
    quaternion q = [eta eps1 eps2 eps3]

    Original author: Thor I. Fossen
    Date:      2001-06-14
    Revisions:
      2022-04-15 - Fixed test to avoid abs(R(3,1)) > 1 and norm(q) > 1
    """
    q = _vector(q, 4)
    R = Rquat(q / np.linalg.norm(q))
    R[2, 0] = np.clip(R[2, 0], -1.0, 1.0)
    return R2euler(R)


# --- Attitude estimation -----------------------------------------------------


def quest(W: ArrayLike, V: ArrayLike) -> tuple[Array, Array]:
    """Return ``(R, q)`` such that W = R @ V, using the QUEST algorithm.

    ``W`` and ``V`` are 3xN arrays holding one vector per column. The sign of
    ``q`` is arbitrary, since q and -q describe the same rotation.

    MATLAB documentation
    --------------------
    From ``LIBRARY/kinematics/quest.m``:

    [R,q] = quest(W,V) computes the quaternion rotation matrix R(q) in SO(3)
    and the corresponding unit quaternion q = [eta eps1 eps2 eps3]
    (optionally output) between to vectors V and W such that: W = R(q) V.

    Usage:
      See exQuest.m

    References:
      Shuster, M. D., Oh, S. D., 1981, Three-axis attitude determination
      from vector observations, Journal of Guidance, Dynamics and Control
      JGC-4(1):70-77.

    Original author: Karl Petter Lindegaard
    Date:      20th June 2001
    Revisions:
      1st August 2001 - Minor changes of notation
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

    MATLAB documentation
    --------------------
    From ``LIBRARY/kinematics/quest6dof.m``:

    [eta,q,R] = quest6dof(y,mb,rcamera) computes the 6-DOF vector
    eta = [x,y,z,phi,theta,psi] and unit quaternion vector
    q = [eta,eps1,eps2,eps3] from three 3x1 marker position measurement
    vectors stacked in y = [y1_e, y2_e, y3_e] using the QUEST algorithm
    (see quest.m). The 3x1 body-frame marker position vectors are stacked
    in mb = [m1_b, m2_b, m3_b].

    Usage:
      See exQuest.m

    Inputs:
       y  = [x1,y1,z1,x2,y2,z2,x3,y3,z3] vector of 3 camera measurements (NED)
       mb = [xm1,ym1,zm1,xm2,ym2,zm2,xm3,ym3,zm3] vector of 3 marker positions (BODY)
       rcamera = [x_c,y_c,z_c] vector of camera position (NED)

    Outputs:
       eta - 6x1 Earth-fixed positions and attitude (Euler angles)
       q   - 4x1 Vector of unit quaternions (optionally)
       R   - 3x3 Rotation matrix from BODY to NED (optionally)

    Original author: Karl-Petter Lindegaard and Thor I. Fossen
    Date:      5th August 2001
    Revisions:
    """
    y = _vector(y, 9).reshape(3, 3).T  # one marker per column
    mb = _vector(mb, 9).reshape(3, 3).T
    pairs = ([0, 1, 0], [2, 2, 1])
    R, q = quest(y[:, pairs[0]] - y[:, pairs[1]], mb[:, pairs[0]] - mb[:, pairs[1]])
    position = _vector(rcamera, 3) + (y.sum(axis=1) - R @ mb.sum(axis=1)) / 3
    return np.concatenate((position, q2euler(q))), q, R


# --- Geodetic coordinates ----------------------------------------------------


def llh2ecef(l: float, mu: float, h: float) -> tuple[float, float, float]:
    """Return ECEF ``(x, y, z)`` from longitude, latitude and height (WGS-84).

    MATLAB documentation
    --------------------
    From ``LIBRARY/kinematics/llh2ecef.m``:

    [x,y,z] = LLH2ECEF(l,mu,h) computes the  ECEF positions (x,y,z)
    from longitude l (rad), latitude mu (rad) and height h above the surface
    of the WGS-84 ellipsoid.

    Original author: Thor I. Fossen
    Date:      2001-06-14
    Revisions:
      2003-01-27 : Defined the l and mu inputs in radians.
      2019-04-30 : Added decimals to r_e and r_p.
      2026-10-07 : Updated the WGS-84 semi-minor axis (E. Krizman)
    """
    e2 = 1 - (_R_POLAR / _R_EQUATOR) ** 2
    N = _R_EQUATOR / np.sqrt(1 - e2 * np.sin(mu) ** 2)
    x = (N + h) * np.cos(mu) * np.cos(l)
    y = (N + h) * np.cos(mu) * np.sin(l)
    z = (N * (1 - e2) + h) * np.sin(mu)
    return float(x), float(y), float(z)


def ecef2llh(x: float, y: float, z: float) -> tuple[float, float, float]:
    """Return longitude, latitude and height ``(l, mu, h)`` from ECEF (WGS-84).

    MATLAB documentation
    --------------------
    From ``LIBRARY/kinematics/ecef2llh.m``:

    [l,mu,h] = ecef2llh(x,y,z) computes the longitude l (rad), latitude mu (rad)
    and height h (m) above the surface of the WGS-84 ellipsoid from the
    ECEF positions (x,y,z).

    Original author: Thor I. Fossen
    Date:     2001-06-07
    Revisions:
      2002-09-01 : Replaced atan2(y/x) by atan2(y,x).
      2002-09-02 : Added the height output h.
      2003-01-27 : Defined angle outputs in radians.
      2020-02-19 : Added decimals to the WGS-84 parameters.
      2026-01-08 : Added robust tan iteration, polar guard, and iteration limit.
      2026-10-07 : Recomputed height from the final latitude iterate (E. Krizman)
    """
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
    """Return ``(l, mu, h)`` from flat-Earth NED coordinates around (l0, mu0).

    MATLAB documentation
    --------------------
    From ``LIBRARY/kinematics/flat2llh.m``:

    [l,mu,h] = flat2llh(xn,yn,zn,l0,mu0,h_ref) computes longitude l (rad),
    latitude mu (rad) and height h (m) for the NED coordinates (xn,yn,zn) using
    a flat Earth coordinate system defined by the WGS-84 ellipsoid. The
    flat Earth coordinate origin is located  at (l0, mu0) with reference
    height h_ref in meters above the surface of the ellipsoid. Both h and h_ref
    are positive upwards, while z is positive downwards (NED).

    Original author: Thor I. Fossen
    Date:      20 July 2018
    Revisions:
      2023-02-04 Updated the formulas for latitude and longitude

    Reference:
    J. Farrell (2008). Aided Navigation: GPS with High Rate Sensors,
      McGraw-Hill Professional, ISBN 9780071493291
    """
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

    MATLAB documentation
    --------------------
    From ``LIBRARY/kinematics/llh2flat.m``:

    [xn,yn,zn] = llh2flat(l,mu,h,l0,mu0,h_ref) computes (xn,yn,zn) for a flat Earth
    coordinate system from longitude l (rad), latitude mu (rad) and height h (m)
    above the surface of the WGS-84 ellipsoid. The flat Earth coordinate
    origin is located  at (l0, mu0) with reference height h_ref in meters
    above the surface of the WGS-84 ellipsoid. Both h and h_ref are positive
    upwards, while z is positive downwards (NED).

    Original author: Thor I. Fossen
    Date:      20 July 2018
    Revisions: 2023-02-04 updated the formulas for latitude and longitude

    Reference:
    J. Farrell (2008). Aided Navigation: GPS with High Rate Sensors,
    McGraw-Hill Professional, ISBN 9780071493291
    """
    Rn, Rm = _flat_earth_radii(mu0)
    xn = (mu - mu0) * (Rm + h_ref)
    yn = (l - l0) * ((Rn + h_ref) * np.cos(mu0))
    return float(xn), float(yn), float(h_ref - h)
