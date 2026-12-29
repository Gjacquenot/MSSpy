from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from golden_utils import assert_matches, load

from msspy.craft import ship_data
from msspy.fdi import demos
from msspy.gnc.nomoto import nomoto
from msspy.hydro.wamit_config import config_parameters
from msspy.library.wave_response import waveresponse345

SCRIPTS = load("vars_case")


def script_name(case: dict) -> str:
    return case["args"][0].split("/")[-2 if "config" in case["args"][0] else -1]


@pytest.mark.parametrize("case", SCRIPTS, ids=script_name)
def test_data_script_matches_octave(case: dict) -> None:
    path = case["args"][0]
    if "config_parameters" in path:
        result = config_parameters(path.split("/")[-2].removesuffix("_wamitData"))
    else:
        name = path.split("/")[-1].removesuffix(".m")
        result = getattr(ship_data, name)()
    expected = case["out"][0]
    assert sorted(result) == sorted(expected)
    assert_matches(result, expected)


@pytest.mark.parametrize("case", load("waveresponse345"))
def test_waveresponse345_matches_octave(case: dict) -> None:
    result = waveresponse345(*case["args"][0])
    expected = case["out"][0]
    assert_matches(result.t, expected["t"])
    assert_matches(result.z, expected["z"])
    assert_matches(np.rad2deg(result.phi), expected["phi"])
    assert_matches(np.rad2deg(result.theta), expected["theta"])


@pytest.mark.parametrize("case", load("nomoto"))
def test_nomoto_matches_octave(case: dict) -> None:
    result = nomoto(*case["args"][0])
    expected = case["out"][0]
    for name in ("w", "mag1", "mag2"):
        assert_matches(getattr(result, name), expected[name])
    assert_matches(np.rad2deg(result.phase1), expected["phase1"])
    assert_matches(np.rad2deg(result.phase2), expected["phase2"])


def test_forceRAO_navalvessel_matches_the_script() -> None:
    """The data file holds what the script prints with five digits."""
    expected = load("forceRAO_navalvessel")[0]["out"][0]
    result = ship_data.forceRAO_navalvessel()
    for name, atol in (("Freq", 5e-4), ("Dir", 5e-4), ("Vel", 5e-2)):
        np.testing.assert_allclose(result[name], expected[name], rtol=0, atol=atol)
    for name in ("Amp", "Phase"):
        for values, recorded in zip(result[name], expected[name], strict=True):
            np.testing.assert_allclose(values[::6], recorded, rtol=1e-4, atol=1e-9)


@pytest.mark.parametrize(
    ("demo", "AinfFlag"), [(demos.Demo_FDIRadMod_WA, 1), (demos.Demo_FDIRadMod_NA, 0)]
)
def test_FDI_demos_match_octave(demo: Callable[..., Any], AinfFlag: int) -> None:
    """The demos are the recorded FDIRadMod cases of the FPSO in heave."""
    (case,) = (
        c
        for c in load("fdi_case")
        if c["args"][:4] == ["fpso.mat", [3, 3], AinfFlag, 2]
    )
    result = demo()
    expected_num, expected_den, expected_Ainf = case["out"]
    num, den = result["Krad"]
    for actual, recorded in (
        (num, expected_num),
        (den, expected_den),
        (result["Ainf_hat"], expected_Ainf),
    ):
        np.testing.assert_allclose(np.squeeze(actual), recorded, rtol=1e-6, atol=1e-9)


def test_argument_checks() -> None:
    with pytest.raises(ValueError, match="vessel"):
        config_parameters("supply")
    with pytest.raises(ValueError, match="encounter"):
        waveresponse345(1, 0, 4, 0.1, 6, 1, 0.65, 20, 80, 19, 6)
