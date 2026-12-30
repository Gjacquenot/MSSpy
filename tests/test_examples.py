from collections.abc import Callable, Mapping, Sequence

import numpy as np
import pytest
from golden_utils import FakeRng, assert_matches, load
from numpy.typing import NDArray

from msspy import demos
from msspy.examples import (
    analysis,
    control,
    estimation,
    forces,
    hydrostatics,
    maneuvering,
    paths,
    vehicle_control,
    waves,
)
from msspy.ins import sim

Array = NDArray[np.float64]

CASES = load("ex_case")


def thin(value: Array, every: int) -> Array:
    """Thin a series along time as ex_case does."""
    value = np.asarray(value)
    if value.ndim == 1:
        return value[::every]
    if value.shape[0] > value.shape[1]:
        return value[::every]
    return value[:, ::every]


def columns(data: Mapping, *names: Sequence[str]) -> Array:
    return np.column_stack(
        [np.broadcast_to(data[n], data["time"].shape) for n in names]
    )


def run_passive_autopilot(sensor_option: int) -> dict:
    d = estimation.exPassiveWavefilterAutopilot(sensor_option, rng=FakeRng())
    names = ("psi", "r", "delta", "delta_c", "psi_w", "y")
    names += ("psi_w_hat", "psi_hat", "r_hat", "b_hat", "bias_true", "y_r")
    return {"simdata": columns(d, *names)}


def run_autopilot() -> dict:
    d = estimation.exKalmanWavefilterAutopilot(rng=FakeRng())
    names = ("psi", "r", "delta", "delta_c", "psi_w", "y")
    names += ("psi_w_hat", "psi_hat", "r_hat", "b_hat")
    d["b"] = np.full(d["time"].size, d["b_true"])
    return {"simdata": columns(d, *names, "b"), "b_true": d["b_true"]}


def run_dp() -> dict:
    d = estimation.exPassiveWavefilterDP(200, rng=FakeRng())
    names = ("eta", "nu", "eta_w", "y", "eta_hat", "nu_hat", "eta_w_hat")
    names += ("b_hat", "tau", "tau_command", "eta_command")
    return {"simdata": np.hstack([d[n] for n in names])}


def run_passive_observer() -> dict:
    d = estimation.exPassiveObs()
    H = np.vstack((d["H"], d["wave"]))
    return {"re": H.real, "im": H.imag, "K1": d["K1"], "K3": d["K3"]}


def run_otter() -> dict:
    d = estimation.exOtterEKF(15)
    return {
        "simdata": np.hstack((d["x"], d["x_prd"], d["n"])),
        "U_g": d["U_g"],
        "chi": d["chi"],
    }


def run_quest() -> dict:
    d = estimation.exQuest()
    angles = {n: np.rad2deg(d[n]) for n in ("phi_quest", "theta_quest", "psi_quest")}
    return d | angles


def run_lq() -> dict:
    d = control.exLQFinHor()
    return {
        "X": d["x"].T,
        "Xref": d["x_ref"].T,
        "H": d["h"].T,
        **{n: d[n] for n in ("u", "p11", "p12", "p22")},
    }


def run_smc() -> dict:
    d = control.exSMC(N=2400)
    names = ("time", "psi", "r", "delta", "delta_c")
    return {"simdata": np.column_stack([*(d[n] for n in names), d["xd"]])}


def run_sta() -> dict:
    d = control.exSTA(N=12000)
    names = ("time", "psi", "r", "delta", "delta_c")
    parts = [*(d[n] for n in names), d["xd"], d["alpha"], d["beta"], d["v"]]
    return {"simdata": np.column_stack(parts)}


def run_kt() -> dict:
    d = control.exKT()
    # the script prints the gain in (deg/s)/deg, which equals 1/s
    return {"rdata": np.rad2deg(d["r"]), "K": d["K"], "T": d["T"]}


def run_mds() -> dict:
    d = analysis.exMDS()
    return {"y1": d["y1"], "y2": d["y2"]}


def run_fft() -> dict:
    return analysis.exFFT(5000, rng=FakeRng())


def run_msi() -> dict:
    d = analysis.exMSI()
    return {"msi_all": d["msi"], "iso_a_z": d["iso_a_z"], "iso_w_e": d["iso_w_e"]}


def run_nomoto() -> dict:
    d = analysis.exNomoto()
    out = {}
    for ship, key in enumerate("ab"):
        H = np.array([d["H1"][ship], d["H2"][ship]])
        phase = np.array([d["phase1"][ship], d["phase2"][ship]])
        out["mag_" + key] = np.abs(H)
        out["phase_" + key] = np.rad2deg(phase)
    return out


def run_kf() -> dict:
    d = estimation.exKF(rng=FakeRng())
    return d | {"X_hat": d["P_hat"]}


def run_observability() -> dict:
    d = control.exObsCtr()
    return d | {"n_aug": d["n_ctrb_integral"]}


def run_plot_gm() -> dict:
    d = hydrostatics.exPlotGM()
    names = ("zn", "BG", "GM_T", "BM_T", "zB", "zG")
    return {f"{n}_values": d[n] for n in names}


def run_wind() -> dict:
    d = forces.exWindForce()
    first, second = d["blendermann94"], d["isherwood72"]
    names = ("CX", "CY", "CK", "CN")
    return {
        **{f"B_{n}": first[n] for n in names},
        "B_tau": first["tau_w"],
        **{n: second[n] for n in names},
        "tau_wind": second["tau_w"],
    }


def run_hermite() -> dict:
    d = paths.exHermiteWaypoints(plotStep=100)
    return d | {"x_path": d["x_path"][::10], "y_path": d["y_path"][::10]}


def run_hybrid_path() -> dict:
    d = paths.exHybridPath()
    return {
        "pd_s": d["pd_s"],
        "d1_s": d["pd_der_s"][0],
        "d2_s": d["pd_der_s"][1],
        "PD": d["pd"][::10],
        "D1": d["pd_der"][0][::10],
        "D2": d["pd_der"][1][::10],
    }


def run_path_gen() -> dict:
    d = paths.exPathGen()
    return d | {"X": d["x"], "DX": d["Dxth"], "Y": d["y"], "DDY": d["DDyth"]}


def run_plot_rao() -> dict:
    d = waves.exPlotRAO()
    motion = d["motionRAO"]["amp"].copy()
    motion[3:] = np.rad2deg(motion[3:])
    amp = np.concatenate((motion, d["forceRAO"]["amp"]))
    phase = np.concatenate((d["motionRAO"]["phase"], d["forceRAO"]["phase"]))
    return {
        "amp": amp[:, ::4],
        "phs": np.rad2deg(phase[:, ::4]),
        "w_m": d["motionRAO"]["w"],
        "w_f": d["forceRAO"]["w"],
    }


def run_wave_force(edits: str) -> dict:
    if "AUV_FUNCTION" in edits:
        args, every = ("AUV_FUNCTION", "Modified PM", True, 1, 1.2, np.pi / 6, 5), 5
    else:
        args, every = ("supply.mat", "JONSWAP", False, 3, 0.8), 25
        args = (*args, np.deg2rad(140), 20)
    d = waves.exWaveForceRAO(*args, rng=FakeRng())
    return d | {n: d[n][::every] for n in ("tau_wave1", "waveElevation")}


def run_wave_motion() -> dict:
    d = waves.exWaveMotionRAO(T_final=20, rng=FakeRng())
    names = ("eta_WF", "nu_WF", "nudot_WF", "waveElevation")
    return d | {n: d[n][::25] for n in names}


def run_pullout() -> dict:
    d = maneuvering.exPullout()
    values = (*d["mariner"], *d["tanker"])
    return dict(zip(("t1", "a1", "b1", "t", "r1", "r2"), values, strict=True))


def run_turn_circle() -> dict:
    d = maneuvering.exTurnCircle()
    first = {f"{n}1": v for n, v in d["mariner"]._asdict().items()}
    return first | d["container"]._asdict()


def run_zigzag() -> dict:
    d = maneuvering.exZigZag(300, 40)
    out = {}
    for suffix, ship in (("1", "mariner"), ("2", "container")):
        out |= {f"{n}{suffix}": v for n, v in d[ship]._asdict().items()}
    auv = d["remus100"]
    return out | {
        "t3": auv.t,
        "N3": auv.states[:, 6],
        "E3": auv.states[:, 7],
        "psi3": np.rad2deg(auv.states[:, 11]),
        "delta3": np.rad2deg(auv.delta_c),
        "U3": auv.U,
    }


def run_rrd2() -> dict:
    d = maneuvering.exRRD2(rng=FakeRng())
    return {
        "t": d["t"][::200],
        "xout": d["x"][::200],
        "G1": d["G1"],
        "G2": d["G2"],
        "p1": np.poly(d["poles_open_loop"]).real,
        "p2": np.poly(d["poles_closed_loop"]).real,
    }


def run_rrd3() -> dict:
    d = maneuvering.exRRD3()
    return {"t": d["t"], "xout": np.column_stack((d["x"], d["U"]))}


def run_maneuvering_model() -> dict:
    vessels = maneuvering.exManeuveringModel(60, rng=FakeRng)
    out = {}
    for choice, d in vessels.items():
        recorded = {"U": d["U"], "waveData": d["waveData"][::20]}
        for name in ("eta_cummins", "eta_eq", "eta_dot", "eta_dot_eq"):
            values = d[name][::20].copy()
            values[:, 3:] = np.rad2deg(values[:, 3:])
            if name.startswith("eta_dot"):
                values[:, 0] -= d["U"]
            recorded[name] = values
        out[f"V{choice}"] = recorded
    return out


def run_gyrostab() -> dict:
    d = vehicle_control.exUSVgyrostab(4, 2, rng=FakeRng())
    on, off = d["gyroOn"], d["gyroOff"]
    return {
        "on_x": on["x"][::20],
        "off_x": off["x"][::20],
        "on_tau": np.column_stack((on["tauCommand"], on["tauApplied"]))[::20],
        "wv": np.column_stack((d["waveElevation"], d["waveLoads"]))[::20],
        "rollRMS": np.rad2deg(d["rollRMS"]),
        "reduction": d["rollReductionPercent"],
    }


def run_wopc(edits: str) -> dict:
    d = vehicle_control.exWOPC(1 if "flag = 1;" in edits else 0, 60)
    return {
        "S": {
            name: value[::20] if np.ndim(value) and len(value) > 100 else value
            for name, value in d.items()
        }
    }


def run_stab(edits: str) -> dict:
    d = demos.StabDemo(int(edits.split("No = ")[2][0]))
    return d | {n: np.rad2deg(d[n]) for n in ("r", "psi", "delta")}


# Scripts that are recorded with several settings, told apart by their edits.
VARIANTS = {
    "exWaveForceRAO": run_wave_force,
    "exWOPC": run_wopc,
    "../mssDemos/StabDemo": run_stab,
}


RUNS = {
    "exAUVHydrostatics": lambda: hydrostatics.exAUVHydrostatics(
        np.deg2rad(10), np.deg2rad(20)
    ),
    "exShipHydrostatics": hydrostatics.exShipHydrostatics,
    "exBoxShapedShip": hydrostatics.exBoxShapedShip,
    "exLoadCondition": hydrostatics.exLoadCondition,
    "exPlotGM": run_plot_gm,
    "exWindForce": run_wind,
    "exWageningen": forces.exWageningen,
    "exHermiteWaypoints": run_hermite,
    "exHybridPath": run_hybrid_path,
    "exPathGen": run_path_gen,
    "exSpline": paths.exSpline,
    "exPlotRAO": run_plot_rao,
    "exWaveMotionRAO": run_wave_motion,
    "exPullout": run_pullout,
    "exTurnCircle": run_turn_circle,
    "exZigZag": run_zigzag,
    "exRRD1": maneuvering.exRRD1,
    "exRRD2": run_rrd2,
    "exRRD3": run_rrd3,
    "exManeuveringModel": run_maneuvering_model,
    "exMovingMass": vehicle_control.exMovingMass,
    "exUSVgyrostab": run_gyrostab,
    "../mssDemos/KinDemo": demos.KinDemo,
    "../mssDemos/WaveDemo": demos.WaveDemo,
    "exEKF": lambda: estimation.exEKF(rng=FakeRng()),
    "exEKFparameterEstimation": lambda: estimation.exEKFparameterEstimation(
        rng=FakeRng()
    ),
    "exFeedback": lambda: control.exFeedback(rng=FakeRng()),
    "exKF": run_kf,
    "exObsCtr": run_observability,
    "exLinspec": analysis.exLinspec,
    "exIntWindup": lambda: control.exIntWindup(rng=FakeRng()),
    "exINSwaveFilter": lambda: estimation.exINSwaveFilter(rng=FakeRng()),
    "exWaveFreqObserver": lambda: estimation.exWaveFreqObserver(rng=FakeRng()),
    "exKalmanWavefilterAutopilot": run_autopilot,
    "exPassiveWavefilterDP": run_dp,
    "exPassiveObs": run_passive_observer,
    "exOtterEKF": run_otter,
    "exQuest": run_quest,
    "exLQFinHor": run_lq,
    "exLQR": control.exLQR,
    "exLQtrack": control.exLQtrack,
    "exQuadProg": control.exQuadProg,
    "exRefMod": control.exRefMod,
    "exSMC": run_smc,
    "exSTA": run_sta,
    "exKT": run_kt,
    "exFFT": run_fft,
    "exMDS": run_mds,
    "exMSI": run_msi,
    "exNomoto": run_nomoto,
    "exResonance": analysis.exResonance,
}

# Fits and ill-conditioned solutions, which agree to fewer digits.
TOLERANCE = {"exKT": 1e-6, "exLinspec": 1e-6, "exQuadProg": 1e-7}


def ids(case: dict) -> str:
    return case["args"][0].split("/")[-1]


@pytest.mark.parametrize("case", CASES, ids=ids)
def test_example_matches_octave(case: dict) -> None:
    name, edits, _, _, names, every = case["args"]
    expected = case["out"][0]
    if name == "exPassiveWavefilterAutopilot":
        result = run_passive_autopilot(1 if "= 1;" in edits[-1][1] else 2)
    elif name in VARIANTS:
        result = VARIANTS[name](str(edits))
    else:
        result = RUNS[name]()
    for key in np.atleast_1d(names):
        actual = result[key]
        if every > 1 and np.ndim(actual):
            actual = thin(actual, every)
        if name in TOLERANCE:
            recorded = np.asarray(expected[key], dtype=float)
            np.testing.assert_allclose(
                np.squeeze(actual), recorded, rtol=TOLERANCE[name], atol=1e-9
            )
        else:
            assert_matches(actual, expected[key])


def test_exRegularWaveEstimation_matches_octave() -> None:
    expected = load("exRegularWaveEstimation")[0]["out"][0]
    for result, recorded in zip(
        analysis.exRegularWaveEstimation(), expected, strict=True
    ):
        assert result.pop("name") == recorded.pop("name")
        assert_matches(result, recorded)


@pytest.mark.parametrize(
    ("example", "replacement"),
    [
        (estimation.exINS_AHRS, "SIMaidedINSeuler"),
        (estimation.exINS_Euler, "SIMaidedINSeuler"),
        (estimation.exINS_MEKF, "SIMaidedINSquat"),
    ],
)
def test_replaced_examples_name_their_simulation(
    example: Callable[[], dict], replacement: str
) -> None:
    message = example()["message"]
    assert message.startswith(f"{example.__name__}.m has been replaced by ")
    assert replacement in message
    assert hasattr(sim, replacement)


def test_example_argument_checks() -> None:
    with pytest.raises(ValueError, match="GNSS"):
        estimation.exEKF(f_s=1, f_gnss=10)
    with pytest.raises(ValueError, match="multiple"):
        estimation.exKF(f_s=10, f_m=3)
    with pytest.raises(ValueError, match="sensor_option"):
        estimation.exPassiveWavefilterAutopilot(3)
    with pytest.raises(ValueError, match="flag"):
        control.exSMC(4)
    with pytest.raises(ValueError, match="Umax"):
        control.exQuadProg(Umax=0.1)


@pytest.mark.parametrize("flag", [1, 2])
def test_exSMC_switching_functions(flag: int) -> None:
    data = control.exSMC(flag, N=200)
    assert np.isfinite(data["delta_c"]).all()


def test_exRRD1_zeros_and_poles_give_the_response() -> None:
    data = maneuvering.exRRD1()
    s = 1j * data["w"]
    for name in ("yaw", "roll", "red_yaw", "red_roll"):
        model = data[name]
        response = (
            model["gain"]
            * np.prod(s[:, None] - model["zeros"], axis=1)
            / np.prod(s[:, None] - model["poles"], axis=1)
        )
        np.testing.assert_allclose(np.abs(response), model["mag"], rtol=1e-6)
        np.testing.assert_allclose(
            np.angle(response * np.exp(-1j * model["phase"])), 0, atol=1e-6
        )


def test_ManDemo_runs_the_chosen_example(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(demos, "exZigZag", lambda: "zigzag")
    assert demos.ManDemo(2) == "zigzag"
    with pytest.raises(ValueError, match="demo"):
        demos.ManDemo(4)


def test_second_batch_argument_checks() -> None:
    with pytest.raises(ValueError, match="Heading"):
        waves.exPlotRAO((45.5,))
    with pytest.raises(ValueError, match="vesselChoice"):
        maneuvering.compareVessel(4)
    with pytest.raises(ValueError, match="maneuver"):
        demos.StabDemo(5)
    with pytest.raises(ValueError, match="flag"):
        vehicle_control.exWOPC(2)
