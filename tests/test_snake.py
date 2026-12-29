import numpy as np
import pytest
from golden_utils import assert_matches, assert_outputs, load

from msspy.craft.snake import (
    eelume,
    eelumeLinkPoses,
    eelumeThrusterMatrix,
)
from msspy.craft.snake_sim import SIMeelume

KC = eelume()


def test_eelume_matches_octave() -> None:
    for case in load("eelume_case"):
        x, u, *current = case["args"]
        assert_outputs(eelume(x, u, KC, *current), case["out"])


def test_model_matches_octave() -> None:
    (case,) = load("eelume_model")
    M, G = np.vstack(KC["M"]), np.vstack(KC["G"])
    assert_outputs((M, G, KC["b"], KC["jointAxis"]), case["out"])


def test_link_drag_matches_octave() -> None:
    for case in load("eelume_drag"):
        link, nu = case["args"]
        assert_matches(KC["d"][link - 1](nu), case["out"][0])


def test_geometry_matches_octave() -> None:
    for case in load("eelume_geometry"):
        pos_b, quat_b, theta = case["args"]
        pos, rot = eelumeLinkPoses(pos_b, quat_b, theta, KC)
        B = eelumeThrusterMatrix(theta, KC)
        assert_outputs((B, pos, np.vstack(rot)), case["out"])


def test_argument_checks() -> None:
    with pytest.raises(ValueError, match="needed"):
        eelume(np.zeros(29))


FIELDS = [
    "state",
    "positionReference",
    "quaternionReference",
    "jointReference",
    "integralError",
    "appliedInput",
    "hysteresisMode",
    "time",
]


def test_SIMeelume_matches_octave() -> None:
    (case,) = load("sim_case")
    data = SIMeelume(*case["args"])
    assert_outputs(tuple(data[name] for name in FIELDS), case["out"])


@pytest.mark.parametrize("T_final", [-1, np.inf, np.nan, [1, 2]])
def test_SIMeelume_rejects_bad_durations(T_final: object) -> None:
    with pytest.raises(ValueError, match="T_final"):
        SIMeelume(T_final)
