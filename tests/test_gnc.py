from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from golden_utils import assert_outputs, load, to_python

from msspy.gnc import (
    allocation,
    control,
    guidance,
    navigation,
    paths,
    reference_models,
    utils,
)
from msspy.gnc.paths import PathProjection

MODULES = (allocation, control, guidance, navigation, paths, reference_models, utils)


def _signals(WP: list, r: int, lambda_: float, s: float) -> dict:
    pd, pd_der = paths.getPathSignals(paths.hybridPath(WP, r, lambda_), s)
    return {"pd": pd, "pd_der": pd_der}


def _coefficients(WP: list, r: int, lambda_: float) -> tuple[list, list]:
    path = paths.hybridPath(WP, r, lambda_)
    return path.a, path.b


def _project(
    w: list[int],
    px: list[float],
    py: list[float],
    x: float,
    y: float,
    pi_h: list[float],
    k_old: int,
    dsFwd: int,
) -> PathProjection:
    result = paths.projectToPath(w, px, py, x, y, pi_h, k_old - 1, dsFwd)
    return result._replace(k=result.k + 1)  # MATLAB indices are 1-based


# Python counterparts of the wrapper functions in generate_gnc.m
WRAPPERS = {
    "hybridPath_signals": _signals,
    "hybridPath_coefficients": _coefficients,
    "order3_nodraw": paths.order3,
    "order5_nodraw": paths.order5,
    "projectToPath": _project,
}

FUNCTIONS = """
    sat satlim allocPseudoinverse refModel refModelPolyExp LOSobserver
    crosstrack crosstrackWpt crosstrackWpt3D addIntermediateWaypoints
    hermiteSpline order3_nodraw order5_nodraw hybridPath_coefficients
    hybridPath_signals projectToPath
""".split()  # noqa: SIM905

# Recorded as sequences of calls, because they keep state between calls
CLASSES = """
    LOSchi ILOSpsi ALOSpsi ALOS3D ALOSpsiHermite headingAutopilot
    integralSMCheading PIDnonlinearMIMO EKF_5states
""".split()  # noqa: SIM905


def lookup(name: str) -> Callable[..., Any]:
    if name in WRAPPERS:
        return WRAPPERS[name]
    return next(getattr(m, name) for m in MODULES if hasattr(m, name))


@pytest.mark.parametrize(
    "name,case",
    [
        pytest.param(name, case, id=f"{name}-{i}")
        for name in FUNCTIONS
        for i, case in enumerate(load(name))
    ],
)
def test_function_matches_octave(name: str, case: dict) -> None:
    result = lookup(name)(*(to_python(a) for a in case["args"]))
    assert_outputs(result, case["out"])


@pytest.mark.parametrize(
    "name,steps",
    [
        pytest.param(name, steps, id=f"{name}-{i}")
        for name in CLASSES
        for i, steps in enumerate(load(name))
    ],
)
def test_class_matches_octave(name: str, steps: list[dict]) -> None:
    obj = lookup(name)()
    for step in steps:
        args = [to_python(a) for a in step["args"]]
        expected = list(step["out"])
        # MATLAB indices are 1-based, the port uses 0-based indices
        if name == "ALOSpsiHermite":
            args[12] -= 1
            expected[1] -= 1
        if name == "ALOSpsi":
            expected[3] -= 1
        assert_outputs(obj(*args), expected)


@pytest.mark.parametrize("name", ["LOSchi", "ALOSpsi", "ALOS3D"])
def test_reference_tracks_reach_the_last_leg(name: str) -> None:
    """Guard against reference data that never switches waypoint."""
    obj = lookup(name)()
    for step in load(name)[0]:
        obj(*(to_python(a) for a in step["args"]))
    assert obj.k == 3


def test_path_passes_through_the_waypoints() -> None:
    WP = np.array([[0, 0], [10, 5], [30, -5], [40, 10]])
    path = paths.hybridPath(WP, 2, 0.3)
    for i, point in enumerate(WP):
        np.testing.assert_allclose(paths.getPathSignals(path, i)[0], point, atol=1e-9)


@pytest.mark.parametrize(
    "call",
    [
        lambda: utils.sat(1, -1),
        lambda: utils.satlim(1, 2, 1),
        lambda: utils.rangeCheck(5, 0, 1),
        lambda: reference_models.LOSobserver(0, 0, 1, 0.1, 0),
        lambda: reference_models.refModelPolyExp(1, 2, 0, 1, "linear"),
        lambda: reference_models.refModelPolyExp(1, 2, 0, 1, "exponential", 1),
        lambda: allocation.allocPseudoinverse(
            np.eye(2), np.eye(2), np.ones((2, 2)), [1, 1]
        ),
        lambda: guidance.LOSchi()(0, 0, 10, 50, guidance.Waypoints([0, 1], [0, 1])),
        lambda: paths.hermiteSpline(guidance.Waypoints([0, 1, 0], [0, 0, 0]), 1, 1),
        lambda: paths.order3([0], [0], 1, 0, 0, 0, 0),
        lambda: navigation.EKF_5states()(0, 0, 0.1, 1, "ECEF", np.eye(2), np.eye(2)),
    ],
)
def test_invalid_input(call: Callable[[], object]) -> None:
    with pytest.raises(ValueError):
        call()
