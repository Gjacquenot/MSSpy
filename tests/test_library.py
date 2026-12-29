from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from golden_utils import assert_matches, assert_outputs, load
from numpy.typing import NDArray

from msspy.hydro import drag
from msspy.library import (
    constants,
    modeling,
    motion_sickness,
    numerical_methods,
    signal_filters,
)

Array = NDArray[np.float64]

MODULES = (
    constants,
    drag,
    modeling,
    motion_sickness,
    numerical_methods,
    signal_filters,
)


def _run(update: Callable[..., Any], inputs: list) -> list[Array]:
    return [update(u) for u in inputs]


# Python counterparts of the wrapper functions in generate_library.m
WRAPPERS = {
    "rk4_linear": lambda h, x, A: numerical_methods.rk4(
        lambda x, A: A @ x, h, x, np.array(A, dtype=float)
    ),
    "makeIntegrator_run": lambda h, x0, inputs: _run(
        signal_filters.makeIntegrator(h, x0), inputs
    ),
    "makeLowPass_run": lambda w_f, h, x0, inputs: _run(
        signal_filters.makeLowPass(w_f, h, x0), inputs
    ),
}

NAMES = """
    mssConstants euler2 rk4_linear invQR expm_squaresPade expm_taylor
    lowPassFilter highPassFilter notchFilter sawToothWave waveFreqObserver
    makeIntegrator_run makeLowPass_run HMmsi ISOmsi
    m2c rbody spheroid imlay61 addedMassSurge Gmtrx gvect gRvect Dmtrx
    modalFromMDG coeffLiftDrag forceLiftDrag crossFlowDrag Hoerner cylinderDrag
    XuuITTC thrConfig wageningen GM_surfaced2submerged
""".split()  # noqa: SIM905


def function(name: str) -> Callable[..., Any]:
    if name in WRAPPERS:
        return WRAPPERS[name]
    return next(getattr(m, name) for m in MODULES if hasattr(m, name))


@pytest.mark.parametrize(
    "name,case",
    [
        pytest.param(name, case, id=f"{name}-{i}")
        for name in NAMES
        for i, case in enumerate(load(name))
    ],
)
def test_matches_octave(name: str, case: dict) -> None:
    # [] is how MATLAB callers ask for a default value
    args = [None if isinstance(a, list) and not a else a for a in case["args"]]
    result = function(name)(*args)
    expected = case["out"]
    if name.endswith("_run"):
        # one recorded output holding the value returned at each step
        for actual, value in zip(result, expected[0], strict=True):
            assert_matches(np.squeeze(actual), value)
    elif name in ("lowPassFilter", "highPassFilter"):
        for actual, value in zip(result, expected, strict=True):
            assert_matches(np.squeeze(actual), value)
    else:
        assert_outputs(result, expected)


# The tests below check mathematical properties, independently of upstream.


def test_matrix_exponentials_agree() -> None:
    A = np.array([[0.0, 1.0], [-1.0, 0.0]])
    rotation = [[np.cos(1), np.sin(1)], [-np.sin(1), np.cos(1)]]
    for expm in (numerical_methods.expm_squaresPade, numerical_methods.expm_taylor):
        np.testing.assert_allclose(expm(A), rotation, atol=1e-6)


@pytest.mark.parametrize(
    "call",
    [
        lambda: numerical_methods.invQR(np.zeros((2, 2))),
        lambda: signal_filters.notchFilter([0, 0], 1, 1, 0.1, 0.1, "FIR"),
        lambda: signal_filters.makeIntegrator(0.1)([1, 2]),
        lambda: drag.Hoerner(0, 1),
        lambda: modeling.imlay61(1, 2, np.zeros(6)),
        lambda: modeling.crossFlowDrag(10, 2, 1, np.zeros(6), "other"),
        lambda: modeling.modalFromMDG(np.eye(3), np.eye(3), np.eye(3)),
    ],
)
def test_invalid_input(call: Callable[[], object]) -> None:
    with pytest.raises(ValueError):
        call()
