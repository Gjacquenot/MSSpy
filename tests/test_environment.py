from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from golden_utils import FakeRng, assert_matches, assert_outputs, load
from numpy.typing import ArrayLike, NDArray

from msspy.library import (
    currents,
    wave_response,
    wave_spectra,
    wind,
)

Array = NDArray[np.float64]


def _test_vessel() -> dict:
    """The synthetic vessel of generate_environment.m."""
    w = np.array([0.1, 0.4, 0.7, 1.0, 1.5, 2.2, 3.0])
    headings = np.deg2rad(np.arange(0, 360, 45))
    amp = [np.outer(dof * np.exp(-w), 2 + np.cos(headings)) for dof in range(1, 7)]
    phase = [0.3 * dof + 0.2 * np.outer(w, np.cos(headings)) for dof in range(1, 7)]
    rao = {"w": w, "amp": amp, "phase": phase}
    drift = {
        "w": w,
        "coeff": [np.outer(j * w, 1 + np.sin(headings)) for j in (1, 2, 3)],
    }
    return {
        "main": {"g": 9.81},
        "headings": headings,
        "forceRAO": rao,
        "motionRAO": rao,
        "drift": drift,
    }


def _wave_history(
    spectrum: str, spreading: int, raoType: str, depth: ArrayLike
) -> dict:
    environment = {
        "Hs": 2,
        "w0": 0.9,
        "spectrumType": spectrum,
        "numFreqIntervals": 12,
        "spreadingFlag": spreading,
        "numDirections": 4,
    }
    environment, model = wave_response.waveInitialization(
        _test_vessel(), environment, raoType, rng=FakeRng()
    )
    depth = None if depth == [] else depth
    steps = []
    for i, t in enumerate([0, 0.5, 0.5, 2, 10], start=1):
        psi = 0.1 * i
        if raoType == "force":
            tau1, zeta, model = wave_response.waveForceRAO(t, model, 3, psi, 2.0, depth)
            tau2, model = wave_response.waveDriftRAO(model, psi, 2.0, depth)
            steps.append([tau1, zeta, tau2])
        else:
            *outputs, model = wave_response.waveMotionRAO(t, model, 3, psi, 2.0)
            steps.append(outputs)
    return {
        "band": environment["frequencyBand"],
        "retained": environment["retainedEnergyFraction"],
        "Omega": model.Omega,
        "Amp": model.Amp,
        "steps": steps,
    }


def _spheroid_rao(a: float, b: float, zn: int, diffraction: int) -> dict:
    vessel = wave_response.spheroidRAO(None, a, b, zn, bool(diffraction))
    rows, columns = np.arange(0, 100, 11), np.arange(0, 36, 5)
    out = {
        key: [H[np.ix_(rows, columns)] for H in vessel["forceRAO"][key]]
        for key in ("Re", "Im", "amp")
    }
    return out | {
        "addedMass": vessel["forceRAO"]["addedMass"],
        "w": vessel["forceRAO"]["w"][rows],
        "headings": vessel["headings"],
    }


def _directional(*args: Any) -> tuple[Array, ...]:
    return wave_spectra.waveDirectionalSpectrum(*args, rng=FakeRng())


FUNCTIONS = {
    "isherwood72": wind.isherwood72,
    "blendermann94": wind.blendermann94,
    "hs2vw": wind.hs2vw,
    "vw2hs": wind.vw2hs,
    "encounter": wave_spectra.encounter,
    # the last MATLAB argument is the plot flag, which the port does not have
    "waveSpectrum": lambda kind, parameter, W, _: wave_spectra.waveSpectrum(
        kind, parameter, W
    ),
    "torsetSpectrum": wave_spectra.torsetSpectrum,
    "seeded_directional": _directional,
}


@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize(
    "name,case",
    [
        pytest.param(name, case, id=f"{name}-{i}")
        for name in FUNCTIONS
        for i, case in enumerate(load(name))
    ],
)
def test_matches_octave(name: str, case: dict) -> None:
    assert_outputs(FUNCTIONS[name](*case["args"]), case["out"])


@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize(
    "name,function,case",
    [
        pytest.param(name, function, case, id=f"{name}-{i}")
        for name, function in (
            ("wave_history", _wave_history),
            ("spheroid_rao", _spheroid_rao),
        )
        for i, case in enumerate(load(name))
    ],
)
def test_structures_match_octave(
    name: str, function: Callable[..., Any], case: dict
) -> None:
    result = function(*case["args"])
    expected = case["out"][0]
    steps = expected.pop("steps", None)
    assert_matches(result, expected)
    if steps is not None:
        for actual_step, step in zip(result["steps"], steps, strict=True):
            for actual, value in zip(actual_step, step, strict=True):
                assert_matches(actual, value)


def test_oceanCurrents_matches_octave() -> None:
    obj = currents.oceanCurrents(rng=FakeRng())
    for step in load("oceanCurrents")[0]:
        assert_outputs(obj(*step["args"]), step["out"])


def test_stochastic_current_is_repeatable_and_bounded() -> None:
    parameters = {
        "h": 0.1,
        "mean": [0.5, 1, 0],
        "T": [10, 10, 10],
        "sigma": [1, 1, 1],
        "min": [0, 0, -0.1],
        "max": [1, 2, 0.1],
    }
    arguments = (0.5, 1, 0, [0, 0, 0], [0, 0, 0], "stochastic", parameters)
    runs = []
    for _ in range(2):
        obj = currents.oceanCurrents(rng=np.random.default_rng(1))
        runs.append([obj(*arguments, t)[0] for t in np.arange(0, 5, 0.1)])
    np.testing.assert_array_equal(runs[0], runs[1])
    speeds = np.linalg.norm(np.array(runs[0])[:, :3], axis=1)
    assert speeds.max() <= 1 + 1e-12


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_waveEncounterPhase_leaves_its_input_unchanged() -> None:
    environment = {
        "Hs": 2,
        "w0": 0.9,
        "spectrumType": "Modified PM",
        "numFreqIntervals": 12,
        "spreadingFlag": False,
        "numDirections": 4,
    }
    _, model = wave_response.waveInitialization(
        _test_vessel(), environment, rng=FakeRng()
    )
    *_, updated = wave_response.waveForceRAO(1.0, model, 0, 0, 0)
    assert model.phaseTime is None and updated.phaseTime == 1.0
    with pytest.raises(ValueError):
        wave_response.waveForceRAO(0.5, updated, 0, 0, 0)


@pytest.mark.parametrize(
    "call",
    [
        lambda: wind.blendermann94(0, 1, 1, 1, 1, 1, 1, 18),
        lambda: wave_spectra.waveSpectrum(9, [1], [1]),
        lambda: wave_spectra.waveDirectionalSpectrum("PM", [1, 1], 4, 2),
        lambda: wave_spectra.waveDirectionalSpectrum("JONSWAP", [1, 1, 3], 0, 2),
        lambda: currents.oceanCurrents()(1, 0, 0, [0, 0], [0, 0, 0]),
        lambda: currents.oceanCurrents()(1, 0, 0, [0, 0, 0], [0, 0, 0], "stochastic"),
        lambda: wave_response.waveInitialization(_test_vessel(), {}, "drift"),
        lambda: wave_response.spheroidRAO(None, 1, 2, 5),
        lambda: wave_response.spheroidRAO(None, 2, 1, 0.5),
    ],
)
def test_invalid_input(call: Callable[[], object]) -> None:
    with pytest.raises(ValueError):
        call()
