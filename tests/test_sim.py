from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
import pytest
from golden_utils import FakeRng, assert_matches, load

from msspy.craft import (
    auv_sim,
    hydrovessel_sim,
    rov_sim,
    ship_sim,
    uav_sim,
    usv_sim,
)
from msspy.hydro.config import hydroVesselConfig
from msspy.ins import sim as ins_sim


def check(name: str, data: Mapping, tables: list, step: Mapping) -> None:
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
    "tanker": (ship_sim.SIMtanker, {}, [["x", "U", "psi_ref", "delta_c", "n_c"]]),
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


AUV = ["z_d", "theta_d", "psi_d", "r_d"]
NPSAUV = [[*AUV, "u_com", "x", "Vc", "betaVc", "vD_c"], ["alos"], ["current"]]
REMUS = [[*AUV, "Vc", "betaVc", "vD_c", "ui", "x"], ["alos"], ["current"]]
WAVES = [["tau_wave1", "tau_wave2", "waveElevation"]]
LAUV = [
    [*AUV, "tau", "x", "Vc", "betaVc", "vD_c", *WAVES[0]],
    ["alos"],
    ["current"],
]
ROV = [["z_ref", "z_d", "psi_d", "y_e", "x", "tau_cmd"]]
ROV[0] += ["tau_wave1", "tau_wave2", "rpm_cmd", "rpm"]

NOISY_CASES |= {
    f"npsauv_{flag}": (auv_sim.SIMnpsauv, {"ControlFlag": flag}, NPSAUV)
    for flag in (1, 2)
}
NOISY_CASES |= {
    f"remus100_{i}": (
        auv_sim.SIMremus100,
        {"ControlFlag": control, "KinematicsFlag": kinematics, "Hs": Hs},
        REMUS + (WAVES if Hs > 0 else []),
    )
    for i, (control, kinematics, Hs) in enumerate(
        [(4, 2, 1), (1, 1, 0), (2, 2, 0.5), (3, 1, 0)], 1
    )
}
NOISY_CASES |= {
    f"lauvMarie_{flag}": (auv_sim.SIMlauvMarie, {"ControlFlag": flag}, LAUV)
    for flag in (1, 2)
}
NOISY_CASES["blueROV2"] = (rov_sim.SIMblueROV2, {}, ROV)
NOISY_CASES["blueROV2Heavy"] = (rov_sim.SIMblueROV2Heavy, {}, ROV)


@pytest.mark.parametrize("name", CASES)
def test_simulation(name: str) -> None:
    function, options, tables = CASES[name]
    case = load(f"sim_{name}")
    check(name, function(case["T_final"], **options), tables, case)


@pytest.mark.parametrize("name", NOISY_CASES)
def test_noisy_simulation(name: str) -> None:
    function, options, tables = NOISY_CASES[name]
    case = load(f"sim_{name}")
    data = function(case["T_final"], rng=FakeRng(), **options)
    if "x_hat" in data:
        data["x_hat9"] = data["x_hat"]
    check(name, data, tables, case)


@pytest.mark.parametrize("T_final", [-1, np.inf, [1, 2]])
def test_simulation_time_is_checked(T_final: object) -> None:
    with pytest.raises(ValueError, match="T_final"):
        ship_sim.SIMfrigate(T_final)


def test_mariner_control_flag_is_checked() -> None:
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
def test_ins_choices_are_checked(
    function: Callable[..., Any], options: dict, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        function(1, **options)


@pytest.mark.parametrize(
    "function, options, message",
    [
        (auv_sim.SIMnpsauv, {"ControlFlag": 3}, "ControlFlag"),
        (auv_sim.SIMremus100, {"ControlFlag": 5}, "ControlFlag"),
        (auv_sim.SIMremus100, {"KinematicsFlag": 3}, "KinematicsFlag"),
        (auv_sim.SIMlauvMarie, {"ControlFlag": 3}, "ControlFlag"),
        (auv_sim.SIMlauvMarie, {"Hs": 0}, "Hs"),
    ],
)
def test_auv_choices_are_checked(
    function: Callable[..., Any], options: dict, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        function(1, **options)


def test_osv() -> None:
    case = load("sim_osv")
    data = ship_sim.SIMosv(case["T_final"], ALLOC=0, rng=FakeRng())
    check("osv", data, [["eta", "nu", "ui"], ["eta_WF"], ["nu_WF"]], case)
    np.testing.assert_allclose(data["eta_total"], data["eta"] + data["eta_WF"])


def test_osv_optimal_allocation() -> None:
    """Octave has no fmincon, so check the properties of the allocation."""
    data = ship_sim.SIMosv(3, rng=FakeRng())
    n, alpha = data["ui"][:, :4], data["ui"][:, 4:]
    assert np.all(np.abs(alpha) <= np.deg2rad(60) + 1e-12)
    rate = np.abs(np.diff(alpha, axis=0)).max()
    assert rate <= 0.05 * 0.3 + 1e-12
    assert np.abs(n).max() > 0  # thrust towards the setpoint
    assert np.all(np.diff(np.hypot(*data["eta"][-20:, :2].T)) < 0)


@pytest.mark.parametrize(
    "i, options",
    [
        (1, {"ControlFlag": 1}),
        (2, {"ControlFlag": 2, "useLegacy": True}),
        (3, {"ControlFlag": 3, "wavesEnabled": True}),
        (4, {"ControlFlag": 4, "wavesEnabled": True}),
    ],
)
def test_otter(i: int, options: dict) -> None:
    case = load(f"sim_otter_{i}")
    data = usv_sim.SIMotter(case["T_final"], rng=FakeRng(), **options)
    fields = ["x", "r_d", "psi_d", "tau_wave1", "tau_wave2", "waveElevation"]
    check("otter", data, [fields], case)


def test_surveyUSV() -> None:
    case = load("sim_surveyUSV")
    data = usv_sim.SIMsurveyUSV(case["T_final"], rng=FakeRng())
    fields = ["nu", "eta", "gimbal", "tau_cmd", "tau_p", "tau_dp", "tau_wave1"]
    for run, expected in zip(("off", "on"), case["out"], strict=True):
        step = {"out": [expected], "step": case["step"]}
        check(run, data[run], [[*fields, "waveElevation"]], step)


def test_skywalkerX8() -> None:
    (case,) = load("skywalker_case")
    data = uav_sim.SIMskywalkerX8(*case["args"])
    names = ["state", "input", "euler", "course", "courseReference"]
    names += ["crossTrackError", "airspeed", "alpha", "beta", "courseCommand", "time"]
    actual = [data[name] for name in names]
    actual += [data["trim"]["state"], data["trim"]["input"]]
    # fminsearch in MATLAB stops short of the trim found by least squares
    for name, value, expected in zip(
        [*names, "trim.state", "trim.input"], actual, case["out"], strict=True
    ):
        np.testing.assert_allclose(value, expected, rtol=1e-5, atol=1e-5, err_msg=name)


def test_hydroVesselConfig() -> None:
    for case in load("hydroVesselConfig"):
        cfg = hydroVesselConfig(*case["args"])
        assert_matches(cfg["damping"], case["out"][0]["damping"])
        for key in ("simulation", "initial", "RAO_update_period"):
            assert_matches({key: cfg[key]}, {key: case["out"][0][key]})
        for group, values in case["out"][0]["environment"].items():
            if group != "spectrumType":
                assert cfg["environment"][group] == pytest.approx(values)
        control = case["out"][0]["control"]
        assert cfg["control"]["mode"] == control["mode"]
        assert_matches(cfg["control"]["dp"], control["dp"])
        assert_matches(cfg["control"]["heading"], control["heading"])


@pytest.mark.parametrize("index", range(5))
def test_SIMhydroVessel(index: int) -> None:
    case = load("hydrovessel_case")[index]
    matFile, T_final, step = case["args"]
    cfg = hydroVesselConfig(matFile)
    cfg["simulation"]["T_final"] = T_final
    cfg["control"]["setpointChangeTime"] = T_final / 2
    data = hydrovessel_sim.SIMhydroVessel(cfg, rng=FakeRng())
    time, simdata = case["out"]
    assert_matches(data["time"][::step], time)
    fields = ["eta", "nu", "tau", "tau_wave1", "tau_wave2", "waveElevation"]
    columns = np.column_stack([data[field] for field in fields])
    assert_matches(columns[::step], simdata)


@pytest.mark.parametrize(
    "function, options, message",
    [
        (ship_sim.SIMosv, {"ALLOC": 2}, "ALLOC"),
        (usv_sim.SIMotter, {"ControlFlag": 5}, "ControlFlag"),
        (usv_sim.SIMotter, {"h": 0.2}, "time step"),
        (usv_sim.SIMotter, {"w0": 0}, "w0"),
    ],
)
def test_usv_choices_are_checked(
    function: Callable[..., Any], options: dict, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        function(1, **options)


def test_hydrovessel_configuration_is_checked() -> None:
    with pytest.raises(ValueError, match="Unsupported hydrodynamic model"):
        hydroVesselConfig("unknown.mat")
    with pytest.raises(ValueError, match="useGenericDefaults"):
        hydroVesselConfig("supply.mat", 2)
    cfg = hydroVesselConfig("supply.mat")
    cfg["control"]["mode"] = "manual"
    with pytest.raises(ValueError, match="Unsupported control system"):
        hydrovessel_sim.SIMhydroVessel(cfg)
