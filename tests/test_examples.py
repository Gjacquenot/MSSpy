import numpy as np
import pytest
from golden_utils import FakeRng, assert_matches, load

from pymss_marine.examples import analysis, control, estimation

CASES = load("ex_case")


def thin(value, every):
    """Thin a series along time as ex_case does."""
    value = np.asarray(value)
    if value.ndim == 1:
        return value[::every]
    if value.shape[0] > value.shape[1]:
        return value[::every]
    return value[:, ::every]


def columns(data, *names):
    return np.column_stack(
        [np.broadcast_to(data[n], data["time"].shape) for n in names]
    )


def run_passive_autopilot(sensor_option):
    d = estimation.exPassiveWavefilterAutopilot(sensor_option, rng=FakeRng())
    names = ("psi", "r", "delta", "delta_c", "psi_w", "y")
    names += ("psi_w_hat", "psi_hat", "r_hat", "b_hat", "bias_true", "y_r")
    return {"simdata": columns(d, *names)}


def run_autopilot():
    d = estimation.exKalmanWavefilterAutopilot(rng=FakeRng())
    names = ("psi", "r", "delta", "delta_c", "psi_w", "y")
    names += ("psi_w_hat", "psi_hat", "r_hat", "b_hat")
    d["b"] = np.full(d["time"].size, d["b_true"])
    return {"simdata": columns(d, *names, "b"), "b_true": d["b_true"]}


def run_dp():
    d = estimation.exPassiveWavefilterDP(200, rng=FakeRng())
    names = ("eta", "nu", "eta_w", "y", "eta_hat", "nu_hat", "eta_w_hat")
    names += ("b_hat", "tau", "tau_command", "eta_command")
    return {"simdata": np.hstack([d[n] for n in names])}


def run_passive_observer():
    d = estimation.exPassiveObs()
    H = np.vstack((d["H"], d["wave"]))
    return {"re": H.real, "im": H.imag, "K1": d["K1"], "K3": d["K3"]}


def run_otter():
    d = estimation.exOtterEKF(15)
    return {
        "simdata": np.hstack((d["x"], d["x_prd"], d["n"])),
        "U_g": d["U_g"],
        "chi": d["chi"],
    }


def run_quest():
    d = estimation.exQuest()
    angles = {n: np.rad2deg(d[n]) for n in ("phi_quest", "theta_quest", "psi_quest")}
    return d | angles


def run_lq():
    d = control.exLQFinHor()
    return {
        "X": d["x"].T,
        "Xref": d["x_ref"].T,
        "H": d["h"].T,
        **{n: d[n] for n in ("u", "p11", "p12", "p22")},
    }


def run_smc():
    d = control.exSMC(N=2400)
    names = ("time", "psi", "r", "delta", "delta_c")
    return {"simdata": np.column_stack([*(d[n] for n in names), d["xd"]])}


def run_sta():
    d = control.exSTA(N=12000)
    names = ("time", "psi", "r", "delta", "delta_c")
    parts = [*(d[n] for n in names), d["xd"], d["alpha"], d["beta"], d["v"]]
    return {"simdata": np.column_stack(parts)}


def run_kt():
    d = control.exKT()
    # the script prints the gain in (deg/s)/deg, which equals 1/s
    return {"rdata": np.rad2deg(d["r"]), "K": d["K"], "T": d["T"]}


def run_mds():
    d = analysis.exMDS()
    return {"y1": d["y1"], "y2": d["y2"]}


def run_fft():
    return analysis.exFFT(5000, rng=FakeRng())


def run_msi():
    d = analysis.exMSI()
    return {"msi_all": d["msi"], "iso_a_z": d["iso_a_z"], "iso_w_e": d["iso_w_e"]}


def run_nomoto():
    d = analysis.exNomoto()
    out = {}
    for ship, key in enumerate("ab"):
        H = np.array([d["H1"][ship], d["H2"][ship]])
        phase = np.array([d["phase1"][ship], d["phase2"][ship]])
        out["mag_" + key] = np.abs(H)
        out["phase_" + key] = np.rad2deg(phase)
    return out


def run_kf():
    d = estimation.exKF(rng=FakeRng())
    return d | {"X_hat": d["P_hat"]}


def run_observability():
    d = control.exObsCtr()
    return d | {"n_aug": d["n_ctrb_integral"]}


RUNS = {
    "exEKF": lambda: estimation.exEKF(rng=FakeRng()),
    "exEKFparamterEstimation": lambda: estimation.exEKFparamterEstimation(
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


def ids(case):
    return case["args"][0]


@pytest.mark.parametrize("case", CASES, ids=ids)
def test_example_matches_octave(case):
    name, edits, _, _, names, every = case["args"]
    expected = case["out"][0]
    if name == "exPassiveWavefilterAutopilot":
        result = run_passive_autopilot(1 if "= 1;" in edits[-1][1] else 2)
    else:
        result = RUNS[name]()
    for key in np.atleast_1d(names):
        actual = thin(result[key], every) if np.ndim(result[key]) else result[key]
        if name in TOLERANCE:
            recorded = np.asarray(expected[key], dtype=float)
            np.testing.assert_allclose(
                np.squeeze(actual), recorded, rtol=TOLERANCE[name], atol=1e-9
            )
        else:
            assert_matches(actual, expected[key])


def test_exRegularWaveEstimation_matches_octave():
    expected = load("exRegularWaveEstimation")[0]["out"][0]
    for result, recorded in zip(
        analysis.exRegularWaveEstimation(), expected, strict=True
    ):
        assert result.pop("name") == recorded.pop("name")
        assert_matches(result, recorded)


def test_example_argument_checks():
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
def test_exSMC_switching_functions(flag):
    data = control.exSMC(flag, N=200)
    assert np.isfinite(data["delta_c"]).all()
