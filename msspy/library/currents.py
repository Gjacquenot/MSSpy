"""Ocean currents ported from MSS ``LIBRARY/environment``."""

from collections.abc import Mapping

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .._simulation import RandomSource
from .kinematics import Rquat, Rzyx, Smtrx, ssa

Array = NDArray[np.float64]

_VECTORS = ("mean", "T", "sigma", "min", "max")


def _parameters(given: Mapping) -> dict:
    required = ("h", *_VECTORS)
    if not all(name in given for name in required):
        raise ValueError("parameters must contain h, mean, T, sigma, min and max")
    p = {name: np.array(given[name], dtype=float).reshape(3) for name in _VECTORS}
    p["h"] = float(given["h"])
    p["id"] = str(given.get("id", "default"))
    if p["h"] <= 0 or np.any(p["T"] <= 0) or np.any(p["sigma"] < 0):
        raise ValueError("h and T must be positive and sigma nonnegative")
    low, mean, high = p["min"], p["mean"], p["max"]
    if (
        np.any(low > mean)
        or np.any(mean > high)
        or low[0] < 0
        or low[2] < -np.pi / 2
        or high[2] > np.pi / 2
        or low[1] < mean[1] - np.pi
        or high[1] > mean[1] + np.pi
    ):
        raise ValueError("Limits must contain the mean and fit the speed/angle ranges")
    return p


def _same(a: dict, b: dict) -> bool:
    return all(np.array_equal(a[key], b[key]) for key in a)


class oceanCurrents:
    """Current velocity and acceleration in BODY.

    The stochastic model keeps one random stream per ``parameters["id"]``, which
    upstream stores in ``persistent`` variables. Create a new object to reset.

    MATLAB documentation
    --------------------
    From ``LIBRARY/environment/oceanCurrents.m``:

    [nu_c, nu_c_dot] = oceanCurrents(Vc,betaVc,gammaVc,attitude,nu2)
    [nu_c, nu_c_dot] = oceanCurrents( ...
        Vc,betaVc,gammaVc,attitude,nu2,'stochastic',parameters,t)
    computes ocean-current velocity and its time derivative in BODY using
    the angle definitions and current models in Fossen (2027, Section 10.3).

    The current is spatially uniform and irrotational. Its NED velocity is

      v_c^n = Vc * [ cos(gammaVc) * cos(betaVc)
                     cos(gammaVc) * sin(betaVc)
                     sin(gammaVc) ]

    Vc is the total speed. The azimuth betaVc is measured from North towards
    East, in the direction towards which the current flows. The elevation
    gammaVc is positive downwards, as defined in Section 10.3. A horizontal
    NED current (gammaVc = 0) can have a vertical BODY component when the
    craft is rolled or pitched.

    With R mapping BODY to NED and nu2 = [p q r]', the outputs are

      nu_c     = [R' * v_c^n; 0; 0; 0]
      nu_c_dot = [-S(nu2) * nu_c(1:3) + R' * v_c_dot^n; 0; 0; 0]

    Inputs:
      Vc:       Total current speed (m/s), nonnegative.
      betaVc:   Current azimuth in NED (rad).
      gammaVc:  Current elevation, positive down (rad), in [-pi/2, pi/2].
      attitude: Euler angles [phi theta psi] (rad), or a scalar-first unit
                quaternion [eta eps1 eps2 eps3]. Row or column vector.
      nu2:      BODY angular velocity [p q r] (rad/s). Row or column vector.
      model:    Optional 'constant' (default) or 'stochastic'.
      parameters: Required for 'stochastic', with fields
          h:     Sampling time (s), positive.
          mean:  Mean values [Vc; betaVc; gammaVc].
          T:     Three positive correlation time constants (s).
          sigma: Three nonnegative diffusion coefficients. Units are
                 (m/s)/sqrt(s) for speed and rad/sqrt(s) for the angles.
          min:   Lower limits [Vc_min; betaVc_min; gammaVc_min].
          max:   Upper limits [Vc_max; betaVc_max; gammaVc_max].
          id:    Optional name for an independent current realization.
                 The default is 'default'.
        Each vector has three elements. Limits must contain the mean, speed
        limits must be nonnegative, and elevation limits lie in [-pi/2, pi/2].
        Azimuth limits use a continuous interval within mean(2) +/- pi;
        e.g. [170,190] degrees is a valid interval across the +/-180 boundary.
        Set gammaVc, mean(3), min(3), max(3), and sigma(3) to zero to retain a
        horizontal stochastic current.
      t:        Simulation time (s), nonnegative. Required for 'stochastic';
                pass t(i) from the main simulation loop.

    Outputs:
      nu_c:        6x1 current velocity [u_c v_c w_c 0 0 0]' at this step.
      nu_c_dot:    6x1 BODY derivative at this step.

    Constant current:
      The input current is constant in NED, so v_c_dot^n = 0. No random
      numbers are drawn and no persistent state is used.

    Stochastic current:
      For each component X of [Vc; betaVc; gammaVc], Section 10.3.2 uses

          dX = -(X - mean)/T * dt + sigma * dW.

      The inputs Vc, betaVc, gammaVc specify the initial current and remain
      fixed in successive calls. The function retains the evolving current
      internally, with a separate state for each parameters.id. Initial
      values are projected onto the limits; azimuth is represented about its
      mean using ssa. The first call defines the start of the sampling grid.

      The unbounded Gauss-Markov process is discretized exactly over h and
      then saturated at min and max. Between sample times, speed, azimuth,
      and elevation are interpolated linearly, preserving their limits.
      v_c_dot^n follows by differentiating the spherical velocity expression.
      This gives a finite-step derivative for the simulated current path;
      ideal white-noise-driven paths have no classical derivative.

      Repeated calls in the same sample interval reuse the stored samples,
      including calls at integration stages. The BODY rotation is evaluated
      anew at each call. Skipped intervals are advanced internally.
      The state restarts automatically if time moves backwards or the
      initial values or stochastic parameters change. A new run starting
      at t = 0 after a completed run therefore needs no clear command.
      Use rng(seed) before a run when a repeatable realization is required.

    Examples (all angles are in radians):
      attitude = [0; deg2rad(10); deg2rad(20)];
      nu2 = [0; 0; 0.01];

    -------------------------------------------------------------------------
    EXAMPLE 1: 2-D CONSTANT CURRENT (HORIZONTAL IN NED)
    -------------------------------------------------------------------------
      [nu_c, nu_c_dot] = oceanCurrents( ...
          0.5, deg2rad(30), 0, attitude, nu2, 'constant');
      % 'constant' is the default and can be omitted.

    -------------------------------------------------------------------------
    EXAMPLE 2: 3-D CONSTANT CURRENT
    -------------------------------------------------------------------------
      % Total speed 0.5 m/s, azimuth 30 deg, elevation 10 deg downwards:
      [nu_c, nu_c_dot] = oceanCurrents( ...
          0.5, deg2rad(30), deg2rad(10), attitude, nu2, 'constant');

    -------------------------------------------------------------------------
    EXAMPLE 3: 2-D STOCHASTIC CURRENT (HORIZONTAL IN NED)
    -------------------------------------------------------------------------
      p2D.h = 0.05;
      p2D.mean = [0.5; deg2rad(30); 0];
      p2D.T = [100; 100; 100];
      p2D.sigma = [0.01; deg2rad(0.1); 0];
      p2D.min = [0.2; deg2rad(20); 0];
      p2D.max = [0.8; deg2rad(40); 0];
      p2D.id = 'horizontal';
      t = 0:p2D.h:10;
      for i = 1:nTimeSteps
          [nu_c, nu_c_dot] = oceanCurrents( ...
              0.5, deg2rad(30), 0, attitude, nu2, 'stochastic', p2D, t(i));
      end

    -------------------------------------------------------------------------
    EXAMPLE 4: 3-D STOCHASTIC CURRENT
    -------------------------------------------------------------------------
      p3D.h = 0.05;
      p3D.mean = [0.5; deg2rad(30); deg2rad(5)];
      p3D.T = [100; 100; 100];
      p3D.sigma = [0.01; deg2rad(0.1); deg2rad(0.05)];
      p3D.min = [0.2; deg2rad(20); deg2rad(-5)];
      p3D.max = [0.8; deg2rad(40); deg2rad(15)];
      p3D.id = 'threeD';
      t = 0:p3D.h:10;
      for i = 1:nTimeSteps
          [nu_c, nu_c_dot] = oceanCurrents( ...
              0.5, deg2rad(30), deg2rad(5), attitude, nu2, ...
              'stochastic', p3D, t(i));
      end

    -------------------------------------------------------------------------
    EXAMPLE 5: HYBRID INPUT, HORIZONTAL SPEED Vc PLUS VERTICAL COMPONENT vD_c
    -------------------------------------------------------------------------
    Vc is the horizontal speed, betaVc is the azimuth, and vD_c is the
    positive-down NED component. Inside the craft function use:

      Vc = 0.5;                 % Horizontal speed (m/s).
      betaVc = deg2rad(30);     % Azimuth (rad).
      vD_c = 0.1;                % Vertical NED component, positive down (m/s).
      Vtotal = hypot(Vc, vD_c);
      gammaVc = atan2(vD_c, Vc);
      [nu_c, nu_c_dot] = oceanCurrents( ...
          Vtotal, betaVc, gammaVc, attitude, nu2, 'constant');

    This gives v_c^n = [Vc * cos(betaVc); Vc * sin(betaVc); vD_c]

    Reference:
      T. I. Fossen (2027). Handbook of Marine Craft Hydrodynamics and Motion
          Control, 3rd ed., Wiley. Section 10.3.

    Original author: Thor I. Fossen
    Date:   2026-11-02
    """

    def __init__(self, rng: RandomSource | None = None) -> None:
        self.rng = np.random.default_rng() if rng is None else rng
        self.streams = {}

    def __call__(
        self,
        Vc: float,
        betaVc: float,
        gammaVc: float,
        attitude: ArrayLike,
        nu2: ArrayLike,
        model: str = "constant",
        parameters: Mapping | None = None,
        t: float | None = None,
    ) -> tuple[Array, Array]:
        """Return ``(nu_c, nu_c_dot)``.

        ``attitude`` is three Euler angles or a unit quaternion, and ``nu2`` the
        body angular velocity.
        """
        if model not in ("constant", "stochastic"):
            raise ValueError("model must be 'constant' or 'stochastic'")
        if not (Vc >= 0 and abs(gammaVc) <= np.pi / 2):
            raise ValueError("Vc must be nonnegative and |gammaVc| <= pi/2")
        attitude = np.asarray(attitude, dtype=float).ravel()
        nu2 = np.asarray(nu2, dtype=float).reshape(3)
        if attitude.size == 3:
            R = Rzyx(*attitude)
        elif attitude.size == 4:
            R = Rquat(attitude)
        else:
            raise ValueError("attitude must have 3 Euler angles or 4 quaternion parts")

        current = np.array([Vc, betaVc, gammaVc], dtype=float)
        rate = np.zeros(3)
        if model == "stochastic":
            if parameters is None or t is None or t < 0:
                raise ValueError("The stochastic model needs parameters and time t")
            current, rate = self._stochastic(current, _parameters(parameters), t)

        V, beta, gamma = current
        cb, sb, cg, sg = np.cos(beta), np.sin(beta), np.cos(gamma), np.sin(gamma)
        v_c_n = V * np.array([cg * cb, cg * sb, sg])
        J = np.array(
            [
                [cg * cb, -V * cg * sb, -V * sg * cb],
                [cg * sb, V * cg * cb, -V * sg * sb],
                [sg, 0, V * cg],
            ]
        )
        v_c_b = R.T @ v_c_n
        v_c_dot_b = -Smtrx(nu2) @ v_c_b + R.T @ (J @ rate)
        return (
            np.concatenate((v_c_b, np.zeros(3))),
            np.concatenate((v_c_dot_b, np.zeros(3))),
        )

    def _stochastic(self, initial: Array, p: dict, t: float) -> tuple[Array, Array]:
        stream = self.streams.get(p["id"])
        if stream is not None:
            tolerance = 16 * np.spacing(max(1, abs(t), abs(stream["lastTime"])))
            if (
                t < stream["lastTime"] - tolerance
                or not np.array_equal(initial, stream["initial"])
                or not _same(p, stream["parameters"])
            ):
                stream = None
        if stream is None:
            start = initial.copy()
            start[1] = p["mean"][1] + ssa(start[1] - p["mean"][1])
            start = np.clip(start, p["min"], p["max"])
            stream = {
                "initial": initial,
                "parameters": p,
                "origin": t,
                "sampleIndex": 0,
                "current": start,
                "next": self._step(start, p),
            }
            self.streams[p["id"]] = stream

        position = (t - stream["origin"]) / p["h"]
        index = np.floor(position + 16 * np.spacing(max(1, abs(position))))
        while stream["sampleIndex"] < index:
            stream["current"] = stream["next"]
            stream["next"] = self._step(stream["current"], p)
            stream["sampleIndex"] += 1
        stream["lastTime"] = t
        fraction = min(1, max(0, position - stream["sampleIndex"]))
        current = (1 - fraction) * stream["current"] + fraction * stream["next"]
        return current, (stream["next"] - stream["current"]) / p["h"]

    def _step(self, current: Array, p: dict) -> Array:
        """Advance the Gauss-Markov process by one sample."""
        decay = np.exp(-p["h"] / p["T"])
        noise = p["sigma"] * np.sqrt(-(p["T"] / 2) * np.expm1(-2 * p["h"] / p["T"]))
        following = (
            p["mean"]
            + decay * (current - p["mean"])
            + noise * self.rng.standard_normal(3)
        )
        return np.clip(following, p["min"], p["max"])
