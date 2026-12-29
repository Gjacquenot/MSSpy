import inspect
import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from msspy.library import kinematics as kin

DATA = Path(__file__).parent / "golden" / "data"

FUNCTIONS = sorted(
    name
    for name, obj in inspect.getmembers(kin, inspect.isfunction)
    if not name.startswith("_") and obj.__module__ == kin.__name__
)

# Index of outputs that are quaternions with an arbitrary sign.
SIGN_FREE = {"quest": 1, "quest6dof": 1}


def cases(name: str) -> list[dict]:
    return json.loads((DATA / f"{name}.json").read_text())


@pytest.mark.parametrize(
    "name,case",
    [
        pytest.param(name, case, id=f"{name}-{i}")
        for name in FUNCTIONS
        for i, case in enumerate(cases(name))
    ],
)
def test_matches_octave(name: str, case: dict) -> None:
    result = getattr(kin, name)(*case["args"])
    if not isinstance(result, tuple):
        result = (result,)
    assert len(result) == len(case["out"])
    for i, (actual, expected) in enumerate(zip(result, case["out"], strict=True)):
        expected = np.asarray(expected, dtype=float)
        if SIGN_FREE.get(name) == i and actual @ expected < 0:
            expected = -expected
        assert np.shape(actual) == expected.shape
        np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-9)


# The tests below check mathematical properties, independently of upstream.


def test_quaternion_and_euler_rotations_agree() -> None:
    angles = (0.4, -0.7, 2.5)
    q = kin.euler2q(*angles)
    np.testing.assert_allclose(kin.Rquat(q), kin.Rzyx(*angles), atol=1e-12)
    np.testing.assert_allclose(kin.q2euler(q), angles, atol=1e-12)


def test_quest_recovers_a_rotation() -> None:
    R = kin.Rzyx(0.2, -0.4, 1.1)
    V = np.array([[1.0, 0.0, 1.0], [0.0, 1.0, 1.0], [0.0, 0.0, 1.0]])
    np.testing.assert_allclose(kin.quest(R @ V, V)[0], R, atol=1e-12)


def test_ecef_round_trip() -> None:
    llh = (-1.3, 0.8, 250.0)
    np.testing.assert_allclose(kin.ecef2llh(*kin.llh2ecef(*llh)), llh, atol=1e-6)


def test_flat_earth_round_trip() -> None:
    origin = (0.18, 1.1, 10.0)
    ned = (120.0, -80.0, 3.0)
    llh = kin.flat2llh(*ned, *origin)
    np.testing.assert_allclose(kin.llh2flat(*llh, *origin), ned, atol=1e-6)


@pytest.mark.parametrize(
    "call",
    [
        lambda: kin.ssa(1.0, "grad"),
        lambda: kin.vex(np.eye(3)),
        lambda: kin.Rquat([1, 1, 0, 0]),
        lambda: kin.Tquat([1, 0]),
    ],
)
def test_invalid_input(call: Callable[[], object]) -> None:
    with pytest.raises(ValueError):
        call()
