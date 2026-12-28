import numpy as np
import pytest
from golden_utils import FakeRng, assert_matches, load

from pymss_marine.craft import auv_sim, ship_sim
from pymss_marine.ins import sim as ins_sim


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


ATTITUDE = [["euler", "b_ars", "quat_est", "b_ars_est"]]
HEAVE = [["x", "x_hat"], ["t_m", "y_m"]]
EULER = [["x_hat9"], ["theta_hat"], ["b_ars_hat"], ["position"]]
QUAT = [["x", "x_ins"], ["position"]]

NOISY_CASES |= {
    f"{script}_{flag}": (getattr(ins_sim, f"SIM{script}"), {"headingFlag": flag}, table)
    for script, table in (("quatMEKF", ATTITUDE), ("quatObserver", ATTITUDE))
    for flag in (1, 2)
}
NOISY_CASES["aidedINSheave"] = (ins_sim.SIMaidedINSheave, {}, HEAVE)
NOISY_CASES |= {
    f"aidedINSeuler_{i}{j}": (
        ins_sim.SIMaidedINSeuler,
        {"attitudeMethod": attitude, "aidingMethod": aiding},
        EULER,
    )
    for i, attitude in enumerate(("compass", "ahrs"), 1)
    for j, aiding in enumerate(("position", "position_velocity"), 1)
}
NOISY_CASES |= {
    f"aidedINSquat_{i}": (
        ins_sim.SIMaidedINSquat,
        dict(
            zip(
                ("attitudeFlag", "velFlag", "applicationFlag", "pseudoFlag"),
                flags,
                strict=True,
            )
        ),
        QUAT,
    )
    for i, flags in enumerate(
        [
            (2, False, False, False),
            (1, True, True, False),
            (2, True, True, True),
            (1, False, False, False),
        ],
        1,
    )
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
    if "x_hat" in data:
        data["x_hat9"] = data["x_hat"]
    check(name, data, tables, case)


@pytest.mark.parametrize("T_final", [-1, np.inf, [1, 2]])
def test_simulation_time_is_checked(T_final):
    with pytest.raises(ValueError, match="T_final"):
        ship_sim.SIMfrigate(T_final)


def test_mariner_control_flag_is_checked():
    with pytest.raises(ValueError, match="ControlFlag"):
        ship_sim.SIMmariner(1, ControlFlag=3)


@pytest.mark.parametrize(
    "function, options, message",
    [
        (ins_sim.SIMquatMEKF, {"headingFlag": 3}, "headingFlag"),
        (ins_sim.SIMaidedINSeuler, {"attitudeMethod": "gyro"}, "attitudeMethod"),
        (ins_sim.SIMaidedINSeuler, {"aidingMethod": "gyro"}, "aidingMethod"),
        (ins_sim.SIMaidedINSquat, {"attitudeFlag": 3}, "attitudeFlag"),
    ],
)
def test_ins_choices_are_checked(function, options, message):
    with pytest.raises(ValueError, match=message):
        function(1, **options)
