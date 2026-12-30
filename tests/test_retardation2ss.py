"""State-space models of retardation functions."""

import numpy as np
import pytest
from scipy.linalg import expm

from msspy.hydro.identification import _imp2ss, retardation2ss

# Two damped oscillators, a system of order 4
A0 = np.array(
    [[-0.5, 2, 0, 0], [-2, -0.5, 0, 0], [0, 0, -1, 4], [0, 0, -4, -1]], dtype=float
)
B0 = np.array([1.0, 0, 1, 0])
C0 = np.array([3.0, 0, 2, 0])


def samples(dT: float) -> np.ndarray:
    return np.array([C0 @ expm(A0 * t) @ B0 for t in np.arange(0, 20, dT)])


def response(A: np.ndarray, B: np.ndarray, C: np.ndarray, D: float) -> np.ndarray:
    identity = np.eye(len(A))
    return np.array(
        [(C @ np.linalg.solve(1j * w * identity - A, B)) + D for w in range(9)]
    )


@pytest.mark.parametrize("order", [4, 10])
def test_a_known_system_is_recovered(order: int) -> None:
    errors = []
    for dT in (0.1, 0.02):
        A, B, C, D = retardation2ss(samples(dT), dT, order)
        # the samples carry no more than 4 states
        assert (A.shape, B.shape, C.shape, D.shape) == ((4, 4), (4, 1), (1, 4), (1, 1))
        assert np.linalg.eigvals(A).real.max() < 0
        # the first sample counts in full, not for half as in an integral
        assert D[0, 0] == pytest.approx(dT * samples(dT)[0] / 2, rel=0.05)
        found = response(A, B[:, 0], C[0], D[0, 0])
        errors.append(np.abs(found - response(A0, B0, C0, 0)).max())
    assert errors[0] < 0.4
    assert errors[1] < errors[0] / 4  # the error falls with dT


def test_the_order_is_reduced() -> None:
    A, B, C, _ = retardation2ss(samples(0.05), 0.05, 2)
    assert (A.shape, B.shape, C.shape) == ((2, 2), (2, 1), (1, 2))
    assert np.linalg.eigvals(A).real.max() < 0


def test_the_states_do_not_change_the_scale() -> None:
    K = samples(0.1)
    A, B, C, D = retardation2ss(K, 0.1, 4)
    A2, B2, C2, D2 = retardation2ss(1000 * K, 0.1, 4)
    np.testing.assert_allclose(
        response(A2, B2[:, 0], C2[0], D2[0, 0]),
        1000 * response(A, B[:, 0], C[0], D[0, 0]),
    )


def test_a_negative_function() -> None:
    K = -samples(0.1)
    A, B, C, D = retardation2ss(K, 0.1, 4)
    assert response(A, B[:, 0], C[0], D[0, 0])[0].real < 0


def test_the_realization_reproduces_the_samples() -> None:
    y = samples(0.1)[:60]
    A, B, C, D = _imp2ss(y, 0)  # nothing left out
    x, found = B, [D]
    for _ in y[1:]:
        found.append(C @ x)
        x = A @ x
    np.testing.assert_allclose(found, y, atol=1e-9)


@pytest.mark.parametrize(
    ("K", "dT", "order", "message"),
    [
        ([1.0], 0.1, 2, "samples"),
        ([1.0, 0.0, 0.0], 0.1, 2, "samples"),
        ([1.0, 0.5], 0.0, 2, "dT"),
        ([1.0, 0.5], 0.1, 0, "order"),
    ],
)
def test_bad_arguments(K: list, dT: float, order: int, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        retardation2ss(K, dT, order)
