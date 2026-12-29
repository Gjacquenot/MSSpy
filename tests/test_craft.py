from collections.abc import Callable

import numpy as np
import pytest
from golden_utils import assert_outputs, load
from numpy.typing import ArrayLike, NDArray

from msspy.craft import auv, semisub, ship, uav, usv
from msspy.ins.functions import gravity

Array = NDArray[np.float64]


def _skywalkerX8(
    x: ArrayLike, ui: ArrayLike, v_w_n: ArrayLike | None = None
) -> tuple[Array, dict]:
    xdot, air = uav.skywalkerX8(x, ui, v_w_n)
    return xdot, air


FUNCTIONS = {
    "DSRV": auv.DSRV,
    "remus100": auv.remus100,
    "npsauv": auv.npsauv,
    "mariner": ship.mariner,
    "container": ship.container,
    "Lcontainer": ship.Lcontainer,
    "tanker": ship.tanker,
    "clarke83": ship.clarke83,
    "frigate": ship.frigate,
    "zeefakkel": ship.zeefakkel,
    "northernClipper": ship.northernClipper,
    "navalvessel": ship.navalvessel,
    "otter_legacy": usv.otter_legacy,
    "surveyUSV": usv.surveyUSV,
    "skywalkerX8": _skywalkerX8,
    "rig_quiet": semisub.rig,
    "gravity": gravity,
}


@pytest.mark.parametrize(
    "name,case",
    [
        pytest.param(name, case, id=f"{name}-{i}")
        for name in FUNCTIONS
        for i, case in enumerate(load(name))
    ],
)
def test_matches_octave(name: str, case: dict) -> None:
    args = case["args"]
    args = args if isinstance(args, list) else [args]
    result = FUNCTIONS[name](*args)
    expected = case["out"]
    if name in ("npsauv", "otter_legacy"):
        # outputs that are only given when the function is called without x
        assert result[3] is None and expected[3] == []
        result, expected = [*result[:3], *result[4:]], [*expected[:3], *expected[4:]]
    if name == "tanker":  # the third output of MATLAB is its own function
        result = (*result, ship.tankerSteering(*args))
    assert_outputs(result, expected)


def test_calls_without_arguments() -> None:
    xdot, U, M = auv.remus100()
    assert xdot.shape == (12,) and U == 0 and M.shape == (6, 6)
    xdot, U, M, B_delta = auv.npsauv()
    assert B_delta.shape == (2, 4)
    xdot, U, M, B_prop, n_min, n_max = usv.otter_legacy()
    assert B_prop.shape == (2, 2) and n_min < 0 < n_max
    xdot, *_ = ship.northernClipper()
    np.testing.assert_array_equal(xdot, 0)
    assert uav.skywalkerX8()["mass"] == 3.364


def test_surveyUSV_does_not_change_tau_ext() -> None:
    args = load("surveyUSV")[0]["args"]
    tau = np.array(args[1], dtype=float)
    usv.surveyUSV(args[0], tau, args[2], args[3])
    np.testing.assert_array_equal(tau, args[1])


@pytest.mark.parametrize(
    "call",
    [
        lambda: auv.DSRV(np.zeros(4), 0),
        lambda: auv.remus100(np.zeros(11), np.zeros(3)),
        lambda: auv.remus100(np.zeros(12), np.zeros(2)),
        lambda: auv.npsauv(np.zeros(12)),
        lambda: auv.npsauv(np.zeros(17), np.zeros(4)),
        lambda: ship.mariner(np.zeros(6), 0),
        lambda: ship.mariner(np.zeros(7), [0, 0]),
        lambda: ship.container(np.zeros(10), [0, 0]),
        lambda: ship.container([1, *[0] * 9], [0, 0]),
        lambda: ship.Lcontainer(np.zeros(9), 0, 0),
        lambda: ship.tanker([1, *[0] * 7], [0, 0, 10]),
        lambda: ship.tanker(np.zeros(8), [0, 0, 200]),
        lambda: ship.frigate(0, 4, 0, 0),
        lambda: ship.zeefakkel(0, 8, 0, 0),
        lambda: usv.otter_legacy(np.zeros(6)),
        lambda: usv.otter_legacy(np.zeros(12), np.zeros(3)),
        lambda: semisub.rig("CO"),
    ],
)
def test_invalid_input(call: Callable[[], object]) -> None:
    with pytest.raises(ValueError):
        call()
