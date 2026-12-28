"""Helpers to compare the port with the reference data recorded from Octave."""

import json
from pathlib import Path

import numpy as np

from pymss_marine.gnc.guidance import Waypoints
from pymss_marine.gnc.paths import PiecewisePolynomial

DATA = Path(__file__).parent / "golden" / "data"


def load(name):
    return json.loads((DATA / f"{name}.json").read_text())


def to_python(value):
    """Convert a recorded MATLAB argument to what the Python function takes."""
    if isinstance(value, dict) and "pos" in value:
        return Waypoints(**value["pos"])
    if isinstance(value, dict) and "breaks" in value:
        return PiecewisePolynomial(value["breaks"], value["coefs"])
    return value


def assert_matches(actual, expected):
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
    assert np.shape(actual) == expected.shape
    np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-9)


def assert_outputs(result, expected):
    """Compare all outputs of a call; ``expected`` lists the MATLAB outputs."""
    if len(expected) == 1:
        result = (result,)
    for actual, value in zip(result, expected, strict=True):
        assert_matches(actual, value)
