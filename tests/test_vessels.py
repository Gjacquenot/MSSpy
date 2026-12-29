import hashlib
import tomllib
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from golden_utils import FakeRng, assert_matches, assert_outputs, load

from msspy.craft import auv, rov, ship, usv
from msspy.craft.hydrovessel import hydroVessel
from msspy.hydro import vessels
from msspy.hydro.maneuvering import computeManeuveringModel
from msspy.library import wave_response

ROOT = Path(__file__).resolve().parents[1]


def _cases(name: str) -> list:
    return [pytest.param(c, id=f"{name}-{i}") for i, c in enumerate(load(name))]


def _given(args: list) -> list:
    """Drop MATLAB [] arguments, which mean "use the default"."""
    return [a for a in args if not (isinstance(a, list) and not a)]


@pytest.mark.parametrize("case", _cases("maneuvering_model"))
def test_computeManeuveringModel(case: dict) -> None:
    file, *args = case["args"]
    original = vessels.loadVessel(file)
    keys = set(original), set(original["powerBased"])
    vessel = computeManeuveringModel(original, *args)
    assert (set(original), set(original["powerBased"])) == keys  # not changed
    expected = case["out"][0]
    for key in ("A_eq", "B_eq", "Bv", "T_126"):
        assert_matches(vessel["powerBased"][key], expected[key])
    for key in ("M", "Minv", "G", "D"):
        assert_matches(vessel[key], expected[key])


@pytest.mark.parametrize("case", _cases("lauv_case"))
def test_lauvMarie(case: dict) -> None:
    model = auv.lauvMarie()
    xdot, vessel = model(*_given(case["args"]))
    assert_outputs((xdot, vessel["D"]), case["out"])


@pytest.mark.parametrize("case", _cases("rov_case"))
def test_rov(case: dict) -> None:
    name, *args = case["args"]
    xdot, vessel, B = getattr(rov, name)()(*args)
    assert_outputs((xdot, vessel["D"], B), case["out"])


@pytest.mark.parametrize("case", _cases("osv_case"))
def test_osv(case: dict) -> None:
    args = _given(case["args"])
    xdot, U, M, thrusters, vessel = ship.osv()(*args)
    assert_outputs((xdot, U, M, thrusters, vessel["D"]), case["out"])


def test_otter() -> None:
    model = usv.otter()
    for step in load("otter")[0]:
        result, expected = model(*step["args"]), step["out"]
        assert result[3] is None and expected[3] == []
        assert_outputs([*result[:3], *result[4:]], [*expected[:3], *expected[4:]])


def test_otter_without_arguments() -> None:
    xdot, *_, B_prop, n_min, n_max = usv.otter()()
    assert xdot.shape == (12,) and B_prop.shape == (2, 2) and n_min < 0 < n_max


@pytest.mark.parametrize(
    "model,arguments",
    [
        (auv.lauvMarie, ()),
        (rov.blueROV2, ()),
        (rov.blueROV2Heavy, ()),
        (ship.osv, ()),
    ],
)
def test_cached_data_follows_the_frequency(
    model: Callable[..., Any], arguments: tuple
) -> None:
    """A reused object gives the same result as a new one after a change."""
    x = np.zeros(12)
    x[0] = 0.5
    second = np.zeros(6)
    obj = model()
    frequency = "omega_powerBased" if model is ship.osv else "w0_spectrum"
    obj(x, second, **{frequency: 1.0})
    again = obj(x, second, **{frequency: 2.0})[0]
    np.testing.assert_allclose(again, model()(x, second, **{frequency: 2.0})[0])


def _variant(file: str, variant: str) -> dict:
    vessel = vessels.loadVessel(file)
    if vessel["main"]["name"] == "supply":
        vessel = computeManeuveringModel(vessel, 1.0)
    else:
        vessel = computeManeuveringModel(vessel, 1.0, [50, 5, 5, 5], [0.2, 0.2])
    vessel.update(kappa_4=5, kappa_5=3, kappa_6=1)
    if variant == "waterline":
        vessel["hydrodynamic_reference"] = "Waterline"
        vessel["r_bG"] = np.array([-3, 0, -1.5])
    elif variant == "semisub":
        vessel["main"]["name"] = "semisub"
    elif variant == "no_C_B":
        del vessel["main"]["C_B"]
    return vessel


@pytest.mark.parametrize("case", _cases("hydro_case"))
def test_hydroVessel(case: dict) -> None:
    file, variant, x, tau, Vc, betaVc = case["args"]
    xdot = hydroVessel(x, tau, _variant(file, variant), Vc, betaVc)
    assert_outputs(xdot, case["out"])


@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize("case", _cases("vessel_waves"))
def test_wave_loads_on_vessel_data(case: dict) -> None:
    file, raoType = case["args"]
    environment = {
        "Hs": 2.5,
        "w0": 0.9,
        "spectrumType": "JONSWAP",
        "numFreqIntervals": 40,
        "spreadingFlag": True,
        "numDirections": 5,
    }
    _, model = wave_response.waveInitialization(
        vessels.loadVessel(file), environment, raoType, rng=FakeRng()
    )
    for t, step in zip([0, 0.7, 3], case["out"][0]["steps"], strict=True):
        if raoType == "force":
            tau1, zeta, model = wave_response.waveForceRAO(t, model, 4, 0.3, 2.0, 5)
            tau2, model = wave_response.waveDriftRAO(model, 0.3, 2.0, 5)
            outputs = [tau1, zeta, tau2]
        else:
            *outputs, model = wave_response.waveMotionRAO(t, model, 4, 0.3, 2.0)
        for actual, value in zip(outputs, step, strict=True):
            assert_matches(actual, value)


def test_bundled_data_files_are_those_of_upstream() -> None:
    """The copies must have the git blob hashes recorded in porting.toml."""
    ports = tomllib.loads((ROOT / "porting.toml").read_text())["port"]
    blobs = {
        Path(p["source"]).name: p["blob"] for p in ports if "vessel_data" in p["target"]
    }
    files = sorted(vessels.DATA.glob("*.mat"))
    assert [f.name for f in files] == sorted(blobs)
    for file in files:
        data = file.read_bytes()
        digest = hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()
        assert digest == blobs[file.name], file.name


def test_resolveHydroVesselFile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bundled = vessels.DATA / "supply.mat"
    assert vessels.resolveHydroVesselFile("supply.mat") == bundled
    assert vessels.resolveHydroVesselFile(bundled) == bundled
    monkeypatch.chdir(tmp_path)
    Path("own.mat").write_bytes(b"")
    assert vessels.resolveHydroVesselFile("own.mat") == Path("own.mat")
    with pytest.raises(FileNotFoundError):
        vessels.resolveHydroVesselFile("missing.mat")


def _surface() -> dict:
    return vessels.loadVessel("supply.mat")


@pytest.mark.parametrize(
    "call",
    [
        lambda: computeManeuveringModel(_surface(), 0),
        lambda: computeManeuveringModel(_surface(), 1, [1, 2], [0, 0, 0]),
        lambda: computeManeuveringModel(_surface(), 1, [1, 2, 3, 4], [0, 0]),
        lambda: computeManeuveringModel(_surface(), 1, [1, 0, 3]),
        lambda: computeManeuveringModel(_surface(), 1, [1, 2, 3], [0, -1, 0]),
        lambda: computeManeuveringModel(_surface(), 1, [1e9, 1e9, 1e9]),
        lambda: computeManeuveringModel(_surface() | {"powerBased": {}}, 1),
        lambda: vessels.hydrodynamicReference({"hydrodynamic_reference": "keel"}),
        lambda: ship.osv()(np.zeros(6), np.zeros(6)),
        lambda: usv.otter()(np.zeros(6)),
    ],
)
def test_invalid_input(call: Callable[[], object]) -> None:
    with pytest.raises(ValueError):
        call()


def test_legacy_damping_percentages() -> None:
    vessel = _surface()
    vessel["powerBased"] = {"kappa_126": [0.1, 0.2, 0.3]}
    with pytest.warns(UserWarning, match="kappa_126"):
        result = computeManeuveringModel(vessel)
    B_eq, Bv = result["powerBased"]["B_eq"], result["powerBased"]["Bv"]
    np.testing.assert_allclose(Bv[5, 5], 0.3 * B_eq[5, 5])
