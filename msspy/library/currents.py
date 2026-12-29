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
