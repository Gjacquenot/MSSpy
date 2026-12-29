import numpy as np
import pytest
from golden_utils import FakeRng, assert_matches, assert_outputs, load

from msspy.ins import attitude, filters, signals

STATELESS = {
    "acc2rollpitch": attitude.acc2rollpitch,
    "staticRollPitchYaw": attitude.staticRollPitchYaw,
    "ins_ahrs": filters.ins_ahrs,
    "ins_euler": filters.ins_euler,
    "ins_mekf": filters.ins_mekf,
    "ins_mekf_psi": filters.ins_mekf_psi,
}


def arguments(values: list) -> list:
    # MATLAB's empty matrix is an argument that the filter ignores or does not use
    return [None if isinstance(v, list) and not v else v for v in values]


@pytest.mark.parametrize("name", STATELESS)
def test_ins_matches_octave(name: str) -> None:
    for case in load(name):
        assert_outputs(STATELESS[name](*arguments(case["args"])), case["out"])


def test_ins_heave_matches_octave() -> None:
    for sequence in load("ins_heave"):
        heave = filters.ins_heave()
        for step in sequence:
            assert_outputs(heave(*step["args"]), step["out"])


def test_quatMEKF_matches_octave() -> None:
    for case in load("mekf_run"):
        quat, b_ars, P_prd, params, imus = case["args"]
        history = []
        for imu in imus:
            quat, b_ars, P_prd = attitude.quatMEKF(quat, b_ars, P_prd, *params, imu)
            history.append(np.concatenate((quat, b_ars)))
        assert_outputs((np.array(history), P_prd), case["out"])


def test_quatObserver_matches_octave() -> None:
    for case in load("observer_run"):
        quat, b_ars, params, imus = case["args"]
        history = []
        for imu in imus:
            quat, b_ars = attitude.quatObserver(quat, b_ars, *params, imu)
            history.append(np.concatenate((quat, b_ars)))
        assert_matches(np.array(history), case["out"][0])


def test_magneticField_matches_octave() -> None:
    for case in load("magneticField"):
        *numbers, name = attitude.magneticField(*case["args"])
        for actual, expected in zip(numbers, case["out"][:3], strict=True):
            assert_matches(actual, expected)
        assert name == case["out"][3]


def test_insSignal_matches_octave() -> None:
    for case in load("signal_run"):
        signalNo, n = case["args"]
        rng = FakeRng()
        x = [1, 2, 3, 0.1, 0.2, 0.3, 0.01, 0, -0.01, 0.1, -0.2, 0.3, 0, 0.001, 0]
        history = []
        for i in range(n):
            x, *imu = signals.insSignal(
                x, 0.1, i * 0.1, 1.1, [13559, 921, 50209], signalNo, rng=rng
            )
            history.append((x, *imu))
        for actual, expected in zip(
            zip(*history, strict=True), case["out"], strict=True
        ):
            assert_matches(np.array(actual), expected)


def test_insSignal_without_rng_and_errors() -> None:
    x, f_imu, w_imu, m_imu = signals.insSignal(
        np.zeros(15), 0.1, 0, 1.1, [1.0, 2.0, 3.0]
    )
    assert x.shape == (15,) and f_imu.shape == w_imu.shape == m_imu.shape == (3,)
    with pytest.raises(ValueError, match="signalNo"):
        signals.insSignal(np.zeros(15), 0.1, 0, 1.1, [1, 2, 3], 3)


def test_attitude_argument_checks() -> None:
    with pytest.raises(ValueError, match="6, 7 or 9"):
        attitude.quatMEKF(
            [1, 0, 0, 0], [0, 0, 0], np.eye(6), 0.1, None, None, 1, None, [0] * 8
        )
    with pytest.raises(ValueError, match="3 columns"):
        attitude.acc2rollpitch(np.ones((2, 4)))
    with pytest.raises(ValueError, match="3 columns"):
        attitude.staticRollPitchYaw(np.ones((2, 4)))
    with pytest.raises(ValueError, match="same shape"):
        attitude.staticRollPitchYaw(np.ones((2, 3)), np.ones((3, 3)))
    with pytest.raises(ValueError, match="between 1 and 30"):
        attitude.magneticField(0)
    phi, theta = attitude.acc2rollpitch([[0.0], [0.0], [-9.81]])
    assert phi == 0 and theta == 0
    quat, _ = attitude.quatObserver(
        [1, 0, 0, 0], [0, 0, 0], 0.1, 1, 1, 1, None, [0, 0, -9.81, 0, 0, 0]
    )
    np.testing.assert_allclose(quat, [1, 0, 0, 0])


def test_velocity_needs_position() -> None:
    with pytest.raises(ValueError, match="y_pos"):
        filters.ins_ahrs(
            np.zeros(9),
            np.eye(9),
            1.1,
            0.1,
            np.eye(6),
            np.eye(3),
            100,
            [0, 0, -9.8],
            [0, 0, 0],
            y_vel=[1, 0, 0],
        )


def test_mekf_keeps_Rd_unchanged() -> None:
    case = load("ins_mekf")[1]
    Rd = dict(case["args"][5])
    filters.ins_mekf(*arguments(case["args"]))
    assert case["args"][5] == Rd
