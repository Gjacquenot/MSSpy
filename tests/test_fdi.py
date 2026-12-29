from collections.abc import Mapping
from typing import Any

import numpy as np
import pytest
from golden_utils import load
from numpy.typing import NDArray

from msspy.fdi import radiation
from msspy.hydro.statespace import ELEMENTS_VERES, vessel2ss
from msspy.hydro.vessels import loadVessel

Array = NDArray[np.float64]


def radmod_inputs(
    vessel: Mapping, i: int, j: int, AinfFlag: int
) -> tuple[Array, Array, float, Array]:
    n = len(vessel["freqs"]) - 1  # without the infinite frequency
    return (
        vessel["freqs"][:n],
        vessel["A"][i, j, :n],
        vessel["A"][i, j, n] * AinfFlag,
        vessel["B"][i, j, :n],
    )


def assert_close(actual: Any, expected: Any) -> None:
    # The fits solve ill-conditioned equations, so allow more than elsewhere.
    np.testing.assert_allclose(np.ravel(actual), np.ravel(expected), rtol=1e-6)
    assert np.size(actual) == np.size(expected)


@pytest.mark.parametrize("case", load("fdi_case"))
def test_FDIRadMod_matches_octave(case: dict) -> None:
    file, dof, AinfFlag, method, clicks, answers = case["args"]
    # The recorded clicks and answers become keyword arguments.
    choice = {}
    if clicks:
        ranges = np.atleast_2d(clicks)
        choice["wmin"], choice["wmax"] = ranges[0]
        if len(ranges) > 1:
            choice["wild"] = ranges[1]
    orders = [a for a in np.atleast_1d(np.array(answers, dtype=object)) if a != ""]
    if orders and orders[0] != "y":
        choice["order"] = orders[0]
    inputs = radmod_inputs(loadVessel(file), dof[0] - 1, dof[1] - 1, AinfFlag)
    opt = {"AinfFlag": AinfFlag, "Method": method}
    (num, den), Ainf_hat = radiation.FDIRadMod(*inputs, opt, **choice)
    expected_num, expected_den, expected_Ainf = case["out"]
    assert len(den) == len(expected_den)
    assert_close(num, expected_num)
    assert_close(den, expected_den)
    assert_close(Ainf_hat, expected_Ainf)


@pytest.mark.parametrize("case", load("vessel2ss_case"))
def test_vessel2ss_matches_octave(case: dict) -> None:
    file, veres, wmax = case["args"]
    vessel = loadVessel(file)
    selections = None
    if veres:  # neither the zero nor the infinite frequency
        vessel["freqs"] = vessel["freqs"][1:-1]
        for name in "ABC":
            vessel[name] = vessel[name][:, :, 1:-1]
        selections = {element: {"order": 4} for element in ELEMENTS_VERES}
    result = vessel2ss(vessel, wmax=wmax, selections=selections)
    expected = case["out"][0]
    for name in ("MA", "Minv", "G", "r_g"):
        assert_close(result[name], expected[name])
    for name in ("Ar", "Br", "Cr", "Dr"):
        for i in range(6):
            for j in range(6):
                recorded = expected[name][6 * j + i]  # column-major cell array
                if result[name][i][j] is None:
                    assert recorded == []
                else:
                    assert np.size(result[name][i][j]) == np.size(recorded)
                    assert_close(result[name][i][j], recorded)


def test_vessel2ss_realizes_the_identified_model() -> None:
    vessel = loadVessel("supply.mat")
    result = vessel2ss(vessel)
    (num, den), _ = radiation.FDIRadMod(*radmod_inputs(vessel, 2, 2, 1))
    A, B, C = (result[name][2][2] for name in ("Ar", "Br", "Cr"))
    for s in (0.3j, 1j, 2.5j):
        response = C @ np.linalg.solve(s * np.eye(len(A)) - A, B)
        assert_close(response.item(), np.polyval(num, s) / np.polyval(den, s))


def test_vessel2ss_skips_elements_without_coupling() -> None:
    vessel = loadVessel("supply.mat")
    vessel["A"][0, 2] = 0
    result = vessel2ss(vessel)
    assert result["Ar"][0][2] == result["Cr"][2][0] == 0
    assert result["Ar"][0][1] is None


@pytest.mark.parametrize(
    "freqs, message",
    [
        ([0.0, 1.0, 5.0], "WAMIT"),
        ([0.5, 1.0, 10.0], "WAMIT"),
        ([0.05, 1.0, 5.0], "at least 0.1"),
        ([0.5, 1.0, 12.0], "between 0 and 10"),
    ],
)
def test_vessel2ss_frequency_checks(freqs: list[float], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        vessel2ss({"freqs": freqs})


def test_EditAB_selects_a_range_and_removes_wild_points() -> None:
    W = np.arange(8.0)
    A, B, Wm = radiation.EditAB(W + 10, W + 20, W)
    np.testing.assert_array_equal(Wm, W[1:])  # the zero frequency is dropped
    A, B, Wm = radiation.EditAB(W + 10, W + 20, W, wmin=1.5, wmax=5.9, wild=[3.4, 9.0])
    np.testing.assert_array_equal(Wm, [2, 4, 5, 6])  # 1.5 rounds to the later 2
    np.testing.assert_array_equal(A, Wm + 10)
    np.testing.assert_array_equal(B, Wm + 20)
    with pytest.raises(ValueError, match="same length"):
        radiation.EditAB([1, 2], [1], [1, 2])
    with pytest.raises(ValueError, match="fewer than two"):
        radiation.EditAB(W, W, W, wmin=3, wmax=3)


def test_order_checks_and_limit() -> None:
    with pytest.raises(ValueError, match="at least 2"):
        radiation.ident_retardation_FD([1, 2], [1, 1], 1)
    inputs = radmod_inputs(loadVessel("blueROV2Heavy.mat"), 0, 0, 1)
    (_, den), _ = radiation.FDIRadMod(*inputs, {"OrdMax": 2})
    assert len(den) - 1 == 3  # OrdMax + 1, as the fit stays poor
