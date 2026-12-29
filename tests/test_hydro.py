from pathlib import Path

import numpy as np
import pytest
from golden_utils import assert_matches, assert_outputs, load

from msspy.hydro import identification, wamit
from msspy.hydro.check import checkHydroVessel
from msspy.hydro.maneuvering import computeManeuveringModel
from msspy.hydro.periods import DPperiods
from msspy.hydro.vessels import loadVessel

WAMIT = Path(__file__).parents[1] / "upstream/MSS/HYDRO/vessels_wamit"


def wamit_source(name: str) -> Path:
    return WAMIT / f"{name}_wamitData" / name


@pytest.mark.parametrize("case", load("wamit_case"), ids=lambda c: c["args"][0])
def test_wamit2vessel_matches_octave(case: dict) -> None:
    name, *dimensions = case["args"]
    vessel = wamit.wamit2vessel(wamit_source(name), *dimensions)
    (expected,) = case["out"]
    main = {k: v for k, v in vessel["main"].items() if k != "name"}
    assert set(main) == set(expected["main"])
    assert_matches(main, expected["main"])
    for field in ("MRB", "r_bB", "r_bG", "freqs", "headings"):
        assert_matches(vessel[field], expected[field])
    assert_matches(vessel["A"][:, :, ::12], expected["A"])
    assert_matches(vessel["B"][:, :, ::12], expected["B"])
    assert_matches(vessel["C"][:, :, 0], expected["C"])
    assert vessel["C"].shape[2] == expected["Cpages"]
    assert_matches(vessel["drift"]["w"], expected["drift_w"])

    columns = [0, 3, 9, 18, 19, 26, 35]
    for kind in ("motion", "force"):
        rao = vessel[f"{kind}RAO"]
        assert_matches(rao["w"], expected[f"{kind}_w"])
        for part, tables in (("amp", rao["amp"]), ("phase", rao["phase"])):
            for table, recorded in zip(tables, expected[f"{kind}_{part}"], strict=True):
                assert_matches(table[::12][:, columns], recorded)
    for table, recorded in zip(
        vessel["drift"]["coeff"], expected["drift_coeff"], strict=True
    ):
        assert_matches(table[::12][:, columns], recorded)
    powerBased = dict(vessel["powerBased"])
    del powerBased["spectrumType"]
    assert_matches(powerBased, expected["powerBased"])


def test_wamit2vessel_input_checks(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="positive"):
        wamit.wamit2vessel(wamit_source("tanker"), 0, 246, 46)
    with pytest.raises(ValueError, match=r"no .*tanker\.8"):
        wamit.wamit2vessel(wamit_source("tanker"), 10, 246, 46, drift=".8")
    with pytest.raises(FileNotFoundError):
        wamit.wamit2vessel(tmp_path / "missing", 10, 246, 46)

    # copies under another name have no default time constants
    for extension in (".1", ".3", ".4", ".9", ".frc", ".out", ".pot"):
        source = Path(f"{wamit_source('tanker')}{extension}")
        (tmp_path / f"ship{extension}").write_bytes(source.read_bytes())
    with pytest.raises(ValueError, match="T_126"):
        wamit.wamit2vessel(tmp_path / "ship", 10, 246, 46)
    with pytest.raises(ValueError, match="nonlinear_456"):
        wamit.wamit2vessel(
            tmp_path / "ship", 10, 246, 46, [40, 3, 4], nonlinear_456=[1, -1, 0]
        )
    (tmp_path / "ship.2").write_bytes((tmp_path / "ship.3").read_bytes())
    with pytest.raises(ValueError, match="force_rao"):
        wamit.wamit2vessel(tmp_path / "ship", 10, 246, 46, [40, 3, 4])
    vessel = wamit.wamit2vessel(
        tmp_path / "ship", 10, 246, 46, [40, 3, 4], force_rao=".2"
    )
    assert vessel["main"]["name"] == "ship"


def test_wamit2vessel_reads_frc_alternative_1(tmp_path: Path) -> None:
    (case,) = load("wamit_frc_case")
    frc, *dimensions = case["args"]
    for extension in (".1", ".3", ".4", ".9", ".out", ".pot"):
        source = Path(f"{wamit_source('tanker')}{extension}")
        (tmp_path / f"tanker{extension}").write_bytes(source.read_bytes())
    (tmp_path / "tanker.frc").write_text(frc.replace("|", "\n"))
    vessel = wamit.wamit2vessel(tmp_path / "tanker", *dimensions)
    assert_outputs(
        (vessel["MRB"], vessel["r_bG"], vessel["main"]["m"], vessel["main"]["CG"]),
        case["out"],
    )


def test_readWamitMeanDrift_checks(tmp_path: Path) -> None:
    file = tmp_path / "ship.9"
    file.write_text("10 0 0 1 1 0 1 0\n")
    with pytest.raises(ValueError, match="headings"):
        wamit.readWamitMeanDrift(file, 1025, 9.81, 1)
    with pytest.raises(ValueError, match="positive"):
        wamit.readWamitMeanDrift(file, -1, 9.81, 1)
    file.write_text("".join(f"10 {h} {h} 1 1 0 1 0\n" for h in range(0, 181, 10)))
    with pytest.raises(ValueError, match="DOF 2"):
        wamit.readWamitMeanDrift(file, 1025, 9.81, 1)


def test_DPperiods_matches_octave() -> None:
    for case in load("dp_case"):
        file, model = case["args"]
        vessel = loadVessel(file)
        if model:
            vessel = computeManeuveringModel(vessel, 1.0)
        assert_outputs(DPperiods(vessel), case["out"])


def test_checkHydroVessel_matches_octave() -> None:
    for case in load("check_case"):
        result = checkHydroVessel(*case["args"])
        summary, M, D, G, hasForceRAO = case["out"]
        assert result.summary == summary
        for name, expected in zip("MDG", (M, D, G), strict=True):
            assert_matches(result.model[name], expected)
        assert result.hasForceRAO == bool(hasForceRAO)


@pytest.mark.parametrize(
    "change, message",
    [
        ({"forceRAO": None}, "missing"),
        ({"headings": [0, 0]}, "incomplete or invalid"),
        ({"MRB": None}, "Missing MRB"),
        ({"freqs": [1.0]}, "Invalid frequency grid"),
        ({"powerBased": {}}, "Missing damping inputs"),
    ],
)
def test_checkHydroVessel_reports_problems(
    monkeypatch: pytest.MonkeyPatch, change: dict, message: str
) -> None:
    vessel = loadVessel("supply.mat")
    for name, value in change.items():
        if value is None:
            del vessel[name]
        else:
            vessel[name] = value
    monkeypatch.setattr("msspy.hydro.check.loadVessel", lambda path: dict(vessel))
    result = checkHydroVessel("supply.mat")
    assert any(message in line for line in result.summary)


def test_fit_siso_fresp_matches_octave() -> None:
    for case in load("fit_case"):
        Omega, H, *rest = case["args"]
        # complex responses are recorded as their real parts only
        s = 1j * np.asarray(Omega)
        H = np.polyval([2, 1], s) / np.polyval([1, 2, 3, 1], s) + 0.01 * np.cos(
            3 * np.asarray(Omega)
        )
        Num, Den, Fresp_hat, stable = identification.fit_siso_fresp(Omega, H, *rest)
        assert_outputs((Num, Den, Fresp_hat.real, Fresp_hat.imag, stable), case["out"])


def test_fit_siso_fresp_method() -> None:
    with pytest.raises(ValueError, match="method"):
        identification.fit_siso_fresp([1, 2], [1, 1], [1, 1], 0, 1, 4)
    with pytest.raises(ValueError, match="same length"):
        identification.invfreqs([1], [1, 2], 0, 1)


@pytest.mark.parametrize("name", ["retardation", "imp2svd", "abc_case"])
def test_identification_matches_octave(name: str) -> None:
    for case in load(name):
        args = case["args"]
        if name == "abc_case":
            result = identification.ABCtransform(loadVessel(args[0]), args[1])
            result = tuple(X[:2, :2, ::10] for X in result)
        elif name == "retardation" and len(args) == 5:
            result = identification.retardation(*args[:3], args[3] - 1, args[4] - 1)
        else:
            result = getattr(identification, name)(*args)
        assert_outputs(result, case["out"])
