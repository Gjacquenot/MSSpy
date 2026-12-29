import numpy as np
import pytest
from golden_utils import assert_matches, assert_outputs, load
from numpy.typing import NDArray

from msspy.craft.ship import mariner
from msspy.gnc.control import lqtracker
from msspy.hydro.vessels import loadVessel, resolveHydroVesselFile
from msspy.library import maneuvering
from msspy.library.periods import vesselPeriods

Array = NDArray[np.float64]

SHIPS = {"mariner": mariner}


@pytest.mark.parametrize("name", ["turncircle", "zigzag", "pullout"])
def test_maneuvers_match_octave(name: str) -> None:
    for case in load(name):
        ship, *args = case["args"]
        result = getattr(maneuvering, name)(SHIPS[ship], *args)
        assert_outputs(result, case["out"])


def test_zigzag6dof() -> None:
    def vehicle(x: Array, ui: Array) -> tuple[Array, float]:
        xdot = np.zeros(12)
        xdot[5] = ui[0] - x[5]  # first-order yaw rate response to the rudder
        xdot[11] = x[5]
        return xdot, 1.0

    result = maneuvering.zigzag6dof(vehicle, np.zeros(12), [0.0], 60, 5, 0.1)
    assert result.states.shape == (601, 12)
    assert np.all(result.delta_c[result.t < 4.5] == 0)
    assert set(np.round(np.rad2deg(result.delta_c[result.t > 5]))) == {-20, 20}
    assert np.rad2deg(np.abs(result.states[:, 11])).max() < 90


def test_maneuver_time_check() -> None:
    with pytest.raises(ValueError, match="t_final"):
        maneuvering.turncircle(mariner, np.zeros(7), 0.1, 10, 20, 1)


def vessel_case(
    file: str, method: str, skew: int | None = None
) -> tuple[Array, Array, Array, Array, Array, str]:
    v = loadVessel(resolveHydroVesselFile(file))
    A, B = np.asarray(v["A"]), np.asarray(v["B"])
    if A.ndim > 3:
        A, B = A[..., 0], B[..., 0]
    C = np.asarray(v["C"])
    while C.ndim > 2:
        C = C[..., 0]
    if skew is not None:
        A = A.copy()
        A[2, 4] += skew
        A[3, 2] -= skew
    return v["freqs"], v["MRB"], A, B, C, method


def test_vesselPeriods_matches_octave() -> None:
    for case in load("periods_case"):
        assert_outputs(vesselPeriods(*vessel_case(*case["args"])), case["out"])


def test_vesselPeriods_input_checks() -> None:
    w, MRB, A, B, C, _ = vessel_case("supply.mat", "decoupled")
    with pytest.raises(ValueError, match="method"):
        vesselPeriods(w, MRB, A, B, C, "other")
    with pytest.raises(ValueError, match="one matrix"):
        vesselPeriods(w[:-1], MRB, A, B, C)
    with pytest.raises(ValueError, match="increasing"):
        vesselPeriods(-np.ravel(w), MRB, A, B, C)


def test_lqtracker_matches_octave() -> None:
    for case in load("lqtracker"):
        for actual, expected in zip(lqtracker(*case["args"]), case["out"], strict=True):
            assert_matches(np.squeeze(actual), expected)
