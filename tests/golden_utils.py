"""Helpers to compare the port with the reference data recorded from Octave."""

import json
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from msspy.gnc.guidance import Waypoints
from msspy.gnc.paths import PiecewisePolynomial

Array = NDArray[np.float64]

DATA = Path(__file__).parent / "golden" / "data"


class FakeRng:
    """The same deterministic numbers as tests/golden/stubs/rand.m and randn.m."""

    def __init__(self) -> None:
        self.k = {"uniform": 0, "normal": 0}  # MATLAB counts them separately

    def _sequence(self, kind: str, size: int | tuple[int, ...] | None) -> float | Array:
        count = 1 if size is None else int(np.prod(size))
        k = self.k[kind]
        values = np.mod(np.arange(k + 1, k + count + 1) * 0.6180339887498949, 1)
        self.k[kind] += count
        return values[0] if size is None else values.reshape(size)

    def random(self, size: int | tuple[int, ...] | None = None) -> float | Array:
        return self._sequence("uniform", size)

    def standard_normal(
        self, size: int | tuple[int, ...] | None = None
    ) -> float | Array:
        return 4 * (self._sequence("normal", size) - 0.5)


def load(name: str) -> Any:
    return json.loads((DATA / f"{name}.json").read_text())


def to_python(value: Any) -> Any:
    """Convert a recorded MATLAB argument to what the Python function takes."""
    if isinstance(value, dict) and "pos" in value:
        return Waypoints(**value["pos"])
    if isinstance(value, dict) and "breaks" in value:
        return PiecewisePolynomial(value["breaks"], value["coefs"])
    return value


def assert_matches(actual: Any, expected: Any) -> None:
    """Compare a Python result with the recorded MATLAB value."""
    if isinstance(expected, dict):
        if isinstance(actual, Waypoints):
            actual, expected = vars(actual), expected["pos"]
        elif hasattr(actual, "_asdict"):
            actual = actual._asdict()
        elif isinstance(actual, PiecewisePolynomial):
            actual = vars(actual)
            expected = {k: expected[k] for k in ("breaks", "coefs")}
        for key, value in expected.items():
            assert_matches(actual[key], value)
        return
    expected = np.asarray(expected, dtype=float)  # null becomes NaN
    if expected.ndim == 0 and np.size(actual) == 1:
        actual = np.squeeze(actual)  # MATLAB has no 1-element vectors
    if np.ndim(actual) > expected.ndim and np.squeeze(actual).shape == expected.shape:
        actual = np.squeeze(actual)  # an (n, 1) matrix is recorded as a vector
    assert np.shape(actual) == expected.shape
    np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-9)


def assert_outputs(result: Any, expected: list) -> None:
    """Compare all outputs of a call; ``expected`` lists the MATLAB outputs."""
    if len(expected) == 1:
        result = (result,)
    for actual, value in zip(result, expected, strict=True):
        assert_matches(actual, value)
