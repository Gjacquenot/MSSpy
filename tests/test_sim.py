import numpy as np
import pytest
from golden_utils import FakeRng, assert_matches, load

from pymss_marine.craft import auv_sim, ship_sim


def check(name, data, tables, step):
    """Compare the fields, in the column order of the MATLAB tables."""
    for fields, expected in zip(tables, step["out"], strict=True):
        columns = np.column_stack([data[field] for field in fields])
        assert_matches(columns[:: step["step"]], expected)


CASES = {
    "clarke83": (ship_sim.SIMclarke83, {}, [["eta", "nu"]]),
    "container": (ship_sim.SIMcontainer, {}, [["x1"], ["x2"]]),
    "frigate": (
        ship_sim.SIMfrigate,
        {},
        [["psi", "r", "delta", "delta_c", "psi_d", "r_d"]],
    ),
    "zeefakkel": (
        ship_sim.SIMzeefakkel,
        {},
        [["psi", "r", "delta", "delta_c", "psi_d", "r_d"]],
    ),
    "tanker": (ship_sim.SIMtanker, {}, [["x", "U", "psi_d"]]),
}

NOISY_CASES = {
    "dsrv": (auv_sim.SIMdsrv, {}, [["x", "delta_s", "theta_d", "z_d"]]),
    "navalvessel": (
        ship_sim.SIMnavalvessel,
        {},
        [["x", "tauN", "U", "position", "psi_d"]],
    ),
    "northernClipper": (
        ship_sim.SIMnorthernClipper,
        {},
        [["nu", "eta", "n", "n_c"]],
    ),
    "semisub": (ship_sim.SIMsemisub, {}, [["eta", "nu"]]),
} | {
    f"mariner_{flag}": (
        ship_sim.SIMmariner,
        {"ControlFlag": flag},
        [
            [
                "x",
                "psi_d",
                "r_d",
                "chi_d",
                "omega_chi_d",
                "delta_c",
                "U_hat",
                "chi_hat",
                "omega_chi_hat",
            ]
        ],
    )
    for flag in (1, 2)
}


@pytest.mark.parametrize("name", CASES)
def test_simulation(name):
    function, options, tables = CASES[name]
    case = load(f"sim_{name}")
    check(name, function(case["T_final"], **options), tables, case)


@pytest.mark.parametrize("name", NOISY_CASES)
def test_noisy_simulation(name):
    function, options, tables = NOISY_CASES[name]
    case = load(f"sim_{name}")
    data = function(case["T_final"], rng=FakeRng(), **options)
    check(name, data, tables, case)


@pytest.mark.parametrize("T_final", [-1, np.inf, [1, 2]])
def test_simulation_time_is_checked(T_final):
    with pytest.raises(ValueError, match="T_final"):
        ship_sim.SIMfrigate(T_final)


def test_mariner_control_flag_is_checked():
    with pytest.raises(ValueError, match="ControlFlag"):
        ship_sim.SIMmariner(1, ControlFlag=3)
