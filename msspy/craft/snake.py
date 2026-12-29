"""The nine-link Eelume underwater robot, ported from MSS ``CRAFT/SNAKE``.

The model ``kc`` is a dictionary with the fields of the MATLAB structure, with
0-based indices. Call ``eelume()`` to build it.

The state is x = [nu_b, theta_dot, pos_b, quat_b, theta]: the BODY velocities of
the base (6), the joint rates (8), the NED position of the base (3), its unit
quaternion (4) and the joint angles (8). The input is 8 joint torques followed
by 12 thruster forces.

Model by Henrik M. Schmidt-Didlaukies.
"""

from collections.abc import Mapping
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.integrate import trapezoid

from ..gnc.utils import sat
from ..ins.functions import gravity
from ..library.currents import oceanCurrents
from ..library.kinematics import Hmtrx, Rquat, Rzyx, Smtrx, Tquat
from ..library.modeling import m2c

Array = NDArray[np.float64]

_current = oceanCurrents()  # only the stateless constant model is used


class JointKinematics(NamedTuple):
    H: list  # parent-to-child twist transforms, one per joint
    phi: Array  # (6, n_joints), joint rate to child twist
    order: list  # links from the base outwards
    parent: list  # parent of each link, -1 for the base
    joint: list  # joint of each link, -1 for the base
    offset: Array  # (3, n_joints), child origin in the parent frame
    rotation: list  # child-to-parent rotations


def _eelumeRigidBodyMass(m: float, l: float, r: float, z_g: float) -> Array:
    """Mass matrix of a cylinder with a rod below it, origin at its start.

    MATLAB documentation
    --------------------
    From ``CRAFT/SNAKE/models/private/eelumeRigidBodyMass.m``:

    M_RB = eelumeRigidBodyMass(m,l,r,z_g) computes the 6x6 rigid body mass matrix of
    a uniform cylinder with a rod placed at the bottom to put the center of
    gravity in the prescribed place. The function assumes x_g = 0.5*l and
    y_g = 0. Furthermore, this function assumes that the reference frame is
    placed at the end of the cylinder with the x-axis pointing into it.

    Original author: Henrik M. Schmidt-Didlaukies
    Date:       2024-08-14
    Revisions:
    """
    m_r = abs(z_g) / r * m
    m_c = m - m_r
    I_c = m_c * np.diag([0.5 * r**2, 0.25 * r**2 + l**2 / 3, 0.25 * r**2 + l**2 / 3])
    I_r = m_r * np.array(
        [[z_g**2, 0, -0.5 * l * z_g], [0, z_g**2 + l**2 / 3, 0],
         [-0.5 * l * z_g, 0, l**2 / 3]]
    )  # fmt: skip
    S = Smtrx([0.5 * l, 0, z_g])
    return np.block([[m * np.eye(3), -m * S], [m * S, I_c + I_r]])


def _eelumeAddedMass(
    rho: float, l: float, r: float, Ca1: float, Ca4: float, Cac: float
) -> Array:
    """Added mass matrix of a cylindrical link.

    MATLAB documentation
    --------------------
    From ``CRAFT/SNAKE/models/private/eelumeAddedMass.m``:

    M_A = eelumeAddedMass(rho,l,r,Ca1,Ca4,Cac) computes the 6x6 added mass matrix
    based on the cross-sectional added mass coefficient Cac, in addition to
    surge and roll added mass coefficients Ca1 and Ca4. Note that this
    function assumes that the reference frame is placed at the end of the
    cylinder with the x-axis pointing into it.

    Original author: Henrik M. Schmidt-Didlaukies
    Date:       2024-08-14
    Revisions:
    """
    k = rho * np.pi * r**2
    M_A = np.diag(
        k
        * np.array(
            [Ca1 * l, Cac * l, Cac * l, Ca4 * r**2 * l, Cac * l**3 / 3, Cac * l**3 / 3]
        )
    )
    M_A[2, 4] = M_A[4, 2] = -0.5 * k * Cac * l**2
    M_A[1, 5] = M_A[5, 1] = 0.5 * k * Cac * l**2
    return M_A


def _eelumeDrag(
    nu: ArrayLike, rho: float, l: float, r: float, Cd1: float, Cd4: float, Cdc: float
) -> Array:
    """Surge, roll and cross-flow drag of a cylindrical link.

    MATLAB documentation
    --------------------
    From ``CRAFT/SNAKE/models/private/eelumeDrag.m``:

    d = eelumeDrag(nu,rho,l,r,Cd1,Cd4,Cdc) computes cylindrical-link drag
    using surge, roll and cross-flow coefficients Cd1, Cd4 and Cdc. The
    frame origin is at the end of the cylinder, with x pointing into it.

    Original author: Henrik M. Schmidt-Didlaukies
    Date:       2024-08-14
    Revisions:
    """
    x = np.linspace(0, l, 10)
    v = nu[1] + x * nu[5]
    w = nu[2] - x * nu[4]
    crossFlow = np.hypot(v, w)[:, None] * np.column_stack((v, w, -x * w, x * v))
    d = np.zeros(6)
    d[0] = -0.5 * rho * np.pi * r**2 * Cd1 * abs(nu[0]) * nu[0]
    d[3] = -0.5 * rho * np.pi * r**4 * l * Cd4 * abs(nu[3]) * nu[3]
    d[[1, 2, 4, 5]] = -rho * r * Cdc * trapezoid(crossFlow, x, axis=0)
    return d


def _eelumeBuild() -> dict:
    """Geometry, mass, drag and thrusters of the vehicle.

    MATLAB documentation
    --------------------
    From ``CRAFT/SNAKE/models/private/eelumeBuild.m``:

    Build the nine-link Eelume model. The origin of each link frame is
    at the start of the link and the positive x-axis points along the link.

    Original author: Henrik M. Schmidt-Didlaukies
    Date:   2024-06-19
    """
    # As upstream, the latitude is given in degrees to gravity(), which takes
    # radians, so g is not the value for Trondheim.
    g = gravity(63.446827)
    rho = 1026

    link_radius = [0.1] * 9
    link_length = [0.8395, 0.084, 1.2760, 0.084, 1.618, 0.084, 1.2760, 0.084, 0.6045]
    z_g = [0.01, 0, 0.01, 0, 0.01, 0, 0.01, 0, 0.01]
    mass_ratio = 0.99  # vehicle mass / displaced water mass
    C_a1 = [0.2] * 9
    C_a4 = [0.1, 0, 0.5, 0, 0.5, 0, 0.5, 0, 0.1]
    C_ac = [1] * 9
    C_d1 = [1, 1, 1.5, 1, 1.5, 1, 1.5, 1, 1]
    C_d4 = [0.1, 0.1, 0.2, 0.1, 0.4, 0.1, 0.2, 0.1, 0.1]
    C_dc = [0.3] * 9
    jointAxis = "zyzyzyzy"

    thruster_position = np.array(
        [
            [0.3645, -0.174, 0], [0.3645, 0.174, 0],
            [0.4745, 0, 0.09], [0.4745, 0, -0.09],
            [0.8665, -0.174, 0], [0.8665, 0.174, 0],
            [0.7565, 0, 0.09], [0.7565, 0, -0.09],
            [0.9115, -0.174, 0], [0.9115, 0.174, 0],
            [0.8015, 0, -0.09], [0.8015, 0, 0.09],
        ]
    )  # fmt: skip
    thrust_direction = np.array(
        [
            [1, 0, -1], [1, 0, 1], [0, 1, 0], [0, -1, 0],
            [1, 0, 0], [1, 0, 0], [0, 1, 0], [0, -1, 0],
            [1, 0, 1], [1, 0, -1], [0, 1, 0], [0, -1, 0],
        ]
    )  # fmt: skip

    n_links = len(link_length)
    n_joints = n_links - 1
    kc = {
        "base": 4,  # link used as the floating base
        "joint_input_max": 18 * np.ones(n_joints),
        "thruster_parent": [2, 2, 2, 2, 4, 4, 4, 4, 6, 6, 6, 6],
        "n_thrusters": len(thruster_position),
        "thrust_max": 50 * np.ones(len(thruster_position)),
        "n_links": n_links,
        "n_joints": n_joints,
        "l": np.array(link_length),
        "M": [],
        "d": [],
        "G": [],
    }

    for i in range(n_links):
        l, r = link_length[i], link_radius[i]
        displacedMass = rho * np.pi * r**2 * l
        m = mass_ratio * displacedMass
        kc["M"].append(
            _eelumeRigidBodyMass(m, l, r, z_g[i])
            + _eelumeAddedMass(rho, l, r, C_a1[i], C_a4[i], C_ac[i])
        )
        kc["d"].append(
            lambda nu, l=l, r=r, i=i: _eelumeDrag(
                nu, rho, l, r, C_d1[i], C_d4[i], C_dc[i]
            )
        )
        r_g = [0.5 * l, 0, z_g[i]]
        r_b = [0.5 * l, 0, 0]
        kc["G"].append(
            g
            * np.vstack(
                (
                    (m - displacedMass) * np.eye(3),
                    m * Smtrx(r_g) - displacedMass * Smtrx(r_b),
                )
            )
        )

    kc["jointRotation"] = []
    kc["jointAxis"] = np.zeros((6, n_joints))
    for j, axis in enumerate(jointAxis):
        if axis == "z":
            kc["jointAxis"][5, j] = 1
            kc["jointRotation"].append(lambda angle: Rzyx(0, 0, angle))
        else:
            kc["jointAxis"][4, j] = 1
            kc["jointRotation"].append(lambda angle: Rzyx(0, angle, 0))

    directions = thrust_direction / np.linalg.norm(
        thrust_direction, axis=1, keepdims=True
    )
    kc["b"] = np.column_stack(
        [
            np.concatenate((d, Smtrx(p) @ d))
            for p, d in zip(thruster_position, directions, strict=True)
        ]
    )

    kc["index"] = {
        "jointRate": 6 + np.arange(n_joints),
        "position": 6 + n_joints + np.arange(3),
        "quaternion": 9 + n_joints + np.arange(4),
        "jointAngle": 13 + n_joints + np.arange(n_joints),
    }
    return kc


def eelumeJointKinematics(theta: ArrayLike, kc: dict) -> JointKinematics:
    """Parent-to-child transforms for both branches of the robot.

    ``H[j]`` maps a parent twist to the child frame, and ``H[j].T`` maps the
    child wrench to the parent.

    MATLAB documentation
    --------------------
    From ``CRAFT/SNAKE/models/eelumeUtils/eelumeJointKinematics.m``:

    Compute parent-to-child motion transforms for both branches of the robot.
    Order lists the links from the base outwards. H and phi are indexed by
    joint. H maps a parent's twist to the child's frame and H' maps the
    child's wrench to the parent. phi maps the joint rate to a child twist.
    """
    theta = np.asarray(theta, dtype=float).ravel()
    base, n_links, n_joints = kc["base"], kc["n_links"], kc["n_joints"]
    order = [*range(base + 1, n_links), *range(base - 1, -1, -1)]
    parent = [*range(1, base + 1), -1, *range(base, n_links - 1)]
    joint = [*range(base), -1, *range(base, n_joints)]
    H, rotation = [], []
    phi = kc["jointAxis"].copy()
    offset = np.zeros((3, n_joints))

    for j in range(n_joints):
        R = kc["jointRotation"][j](theta[j])
        p = np.array([kc["l"][j], 0, 0])
        if j < base:  # towards the tail the child is the first link of the joint
            R = R.T
            p = -R @ p
        offset[:, j] = p
        rotation.append(R)
        H.append(np.block([[R.T, R.T @ Hmtrx(p)[:3, 3:]], [np.zeros((3, 3)), R.T]]))
        if j < base:
            phi[:, j] = -H[j] @ phi[:, j]
    return JointKinematics(H, phi, order, parent, joint, offset, rotation)


def eelumeLinkPoses(
    pos_b: ArrayLike, quat_b: ArrayLike, theta: ArrayLike, kc: dict
) -> tuple[Array, list]:
    """Return ``(pos, rot)``: NED link origins (3, n_links) and rotations to NED.

    MATLAB documentation
    --------------------
    From ``CRAFT/SNAKE/models/eelumeUtils/eelumeLinkPoses.m``:

    [pos, rot] = eelumeLinkPoses(pos_b,quat_b,theta,kc) returns the NED link
    origins as columns of pos and the link-to-NED rotations as cells of rot.
    The model structure kc is returned by eelume().

    Original author: Henrik M. Schmidt-Didlaukies
    Date:   2024-08-14
    """
    kin = eelumeJointKinematics(theta, kc)
    pos = np.zeros((3, kc["n_links"]))
    rot = [None] * kc["n_links"]
    pos[:, kc["base"]] = np.ravel(pos_b)
    rot[kc["base"]] = Rquat(quat_b)
    for i in kin.order:
        j, p = kin.joint[i], kin.parent[i]
        pos[:, i] = pos[:, p] + rot[p] @ kin.offset[:, j]
        rot[i] = rot[p] @ kin.rotation[j]
    return pos, rot


def eelumeThrusterMatrix(theta: ArrayLike, kc: dict) -> Array:
    """Map thruster forces to the base wrench followed by the joint torques.

    MATLAB documentation
    --------------------
    From ``CRAFT/SNAKE/models/eelumeUtils/eelumeThrusterMatrix.m``:

    B = eelumeThrusterMatrix(theta,kc) maps the thruster forces to a base
    wrench followed by the joint torques. The model structure kc is
    returned by eelume().

    Original author: Henrik M. Schmidt-Didlaukies
    Date:   2024-08-14

    Reference:
    H. M. Schmidt-Didlaukies, A. J. Sorensen, K. Y. Pettersen (2018).
    Modeling of Articulated Underwater Robots for Simulation and Control.
    IEEE/OES Autonomous Underwater Vehicle Workshop.
    """
    kin = eelumeJointKinematics(theta, kc)
    B = np.zeros((6 + kc["n_joints"], kc["n_thrusters"]))
    for k in range(kc["n_thrusters"]):
        i = kc["thruster_parent"][k]
        wrench = kc["b"][:, k]
        while i != kc["base"]:
            j = kin.joint[i]
            B[6 + j, k] = kin.phi[:, j] @ wrench
            wrench = kin.H[j].T @ wrench
            i = kin.parent[i]
        B[:6, k] = wrench
    return B


def _linkBias(kc: Mapping, i: int, nu_r: Array, nu_c_dot: Array, down: Array) -> Array:
    M = kc["M"][i]
    return m2c(M, nu_r) @ nu_r - M @ nu_c_dot - kc["d"][i](nu_r) - kc["G"][i] @ down


def eelume(
    x: ArrayLike | None = None,
    u: ArrayLike | None = None,
    kc: dict | None = None,
    Vc: float = 0,
    betaVc: float = 0,
    vD_c: float = 0,
) -> dict | tuple[Array, Array]:
    """Return ``(xdot, uApplied)``, or the model ``kc`` when called without arguments.

    ``Vc`` is the horizontal current speed (m/s), ``betaVc`` its NED azimuth
    (rad) and ``vD_c`` its downward speed (m/s). ``uApplied`` is ``u`` after
    saturation.

    MATLAB documentation
    --------------------
    From ``CRAFT/SNAKE/models/eelume.m``:

    kc = eelume() builds the nine-link Eelume underwater robot model.

    [xdot, uApplied] = eelume(x,u,kc,Vc,betaVc,vD_c) evaluates the articulated
    body dynamics and returns the applied actuator inputs after saturation.
    The optional current arguments default to zero. Vc is horizontal speed
    (m/s), betaVc is NED azimuth (rad), and vD_c is positive-down speed (m/s).

    The state is x = [nu_b; theta_dot; pos_b; quat_b; theta], where nu_b
    contains the six BODY velocities of the base (m/s and rad/s), pos_b is
    its NED position (m), and quat_b is its scalar-first unit quaternion.
    theta and theta_dot contain the eight joint angles (rad) and rates
    (rad/s). The input u contains eight joint torques (N m) followed by
    twelve thruster forces (N).

    Original author: Henrik M. Schmidt-Didlaukies
    Date:   2024-06-19
    Revisions:
      2026-12-01: Integrated the simulation model with the MSS Toolbox.

    References:
    S. McMillan, D. E. Orin, R. B. McGhee (1995). Efficient Dynamic
       Simulation of an Underwater Vehicle with a Robotic Manipulator.
       IEEE Transactions on Systems, Man, and Cybernetics, vol. 25, no. 8.
    R. Featherstone (2008). Rigid Body Dynamics Algorithms. Springer.
    T. I. Fossen (2027). Handbook of Marine Craft Hydrodynamics and
       Motion Control. 3rd ed., Wiley.

    See also SIMeelume, eelumeThrusterMatrix, eelumeLinkPoses.
    """
    if x is None and u is None and kc is None:
        return _eelumeBuild()
    if x is None or u is None or kc is None:
        raise ValueError("x, u and kc are needed to evaluate the dynamics")

    x = np.asarray(x, dtype=float).ravel()
    n_links, n_joints, base = kc["n_links"], kc["n_joints"], kc["base"]
    uApplied = sat(
        np.ravel(u), np.concatenate((kc["joint_input_max"], kc["thrust_max"]))
    )
    jointTorque = uApplied[:n_joints]
    thrust = uApplied[n_joints:]
    q_b = x[kc["index"]["quaternion"]]
    theta = x[kc["index"]["jointAngle"]]
    theta_dot = x[kc["index"]["jointRate"]]
    nu_b = x[:6]

    rot_b = Rquat(q_b)
    nu_c, nu_c_dot = _current(
        np.hypot(Vc, vD_c), betaVc, np.arctan2(vD_c, Vc), q_b, nu_b[3:]
    )
    kin = eelumeJointKinematics(theta, kc)
    H, phi = kin.H, kin.phi

    nu = np.zeros((6, n_links))
    current = np.zeros((3, n_links))
    down = np.zeros((3, n_links))
    c = np.zeros((6, n_joints))
    b_art = np.zeros((6, n_links))
    M_art = [M.copy() for M in kc["M"]]
    U = np.zeros((6, n_joints))
    V = np.zeros(n_joints)
    u_art = np.zeros(n_joints)

    # Forward pass: link velocities, currents and gravity direction
    nu[:, base] = nu_b
    current[:, base] = nu_c[:3]
    down[:, base] = rot_b[2]
    b_art[:, base] = _linkBias(kc, base, nu_b - nu_c, nu_c_dot, down[:, base])

    for i in kin.order:
        j, p = kin.joint[i], kin.parent[i]
        R_child_parent = H[j][:3, :3]
        down[:, i] = R_child_parent @ down[:, p]
        current[:, i] = R_child_parent @ current[:, p]
        jointVelocity = phi[:, j] * theta_dot[j]
        nu[:, i] = H[j] @ nu[:, p] + jointVelocity
        angularSkew = Smtrx(nu[3:, i])

        # spatial cross product of the link and joint velocities
        c[:, j] = np.concatenate(
            (
                angularSkew @ jointVelocity[:3] + Smtrx(nu[:3, i]) @ jointVelocity[3:],
                angularSkew @ jointVelocity[3:],
            )
        )
        nu_r = nu[:, i] - np.concatenate((current[:, i], np.zeros(3)))
        link_c_dot = np.concatenate((-angularSkew @ current[:, i], np.zeros(3)))
        b_art[:, i] = _linkBias(kc, i, nu_r, link_c_dot, down[:, i])

    for k in range(kc["n_thrusters"]):
        b_art[:, kc["thruster_parent"][k]] -= kc["b"][:, k] * thrust[k]

    # Backward pass: transmit articulated inertias and biases to the base
    for i in reversed(kin.order):
        j, p = kin.joint[i], kin.parent[i]
        U[:, j] = M_art[i] @ phi[:, j]
        V[j] = phi[:, j] @ U[:, j]
        u_art[j] = jointTorque[j] - phi[:, j] @ b_art[:, i]
        M_reduced = M_art[i] - np.outer(U[:, j], U[:, j]) / V[j]
        b_reduced = b_art[:, i] + M_reduced @ c[:, j] + U[:, j] * u_art[j] / V[j]
        M_art[p] = M_art[p] + H[j].T @ M_reduced @ H[j]
        b_art[:, p] = b_art[:, p] + H[j].T @ b_reduced

    # Forward pass: base and joint accelerations
    alpha = np.zeros((6, n_links))
    theta_ddot = np.zeros(n_joints)
    alpha[:, base] = -np.linalg.solve(M_art[base], b_art[:, base])
    for i in kin.order:
        j = kin.joint[i]
        alpha_parent = H[j] @ alpha[:, kin.parent[i]] + c[:, j]
        theta_ddot[j] = (u_art[j] - U[:, j] @ alpha_parent) / V[j]
        alpha[:, i] = alpha_parent + phi[:, j] * theta_ddot[j]

    pos_dot = rot_b @ nu_b[:3]
    quat_dot = Tquat(q_b) @ nu_b[3:]
    xdot = np.concatenate((alpha[:, base], theta_ddot, pos_dot, quat_dot, theta_dot))
    return xdot, uApplied
