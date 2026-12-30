"""The functions that print, and the window of the vehicle particulars."""

from pathlib import Path

import numpy as np
import pytest

from msspy.gnc.utils import displayVesselStructure
from msspy.hydro.vessels import displayHydroData
from msspy.library.plotting import displayVehicleData

FIGS = Path(__file__).parents[1] / "upstream/MSS/CRAFT/AUV/models/figs"


def test_hydro_data(capsys: pytest.CaptureFixture) -> None:
    vessel = {
        "main": {"Lpp": 76.2, "m": 6.3622e6, "CG": [3.93, -0.0, 12.5], "B": "wide"},
        "M": np.diag([9.62e7, np.nan]),
        "G": np.zeros((2, 2, 3)),  # only the first page is shown
    }
    text = displayHydroData(vessel)
    assert capsys.readouterr().out == text
    assert text.splitlines() == [
        "VESSEL MAIN CHARACTERISTICS",
        f"{'Length (L)':<43} 76.2 m",
        f"{'Mass (m)':<43} 6.3622e+06 kg",
        f"{'Center of gravity (r_bG)':<43} [3.93 0 12.5] m",
        "",
        "System inertia matrix M = MRB + MA",
        "  9.62e+07          0 ",
        "         0        NaN ",
        "",
        "Restoring matrix G",
        "         0          0 ",
        "         0          0 ",
    ]
    assert displayHydroData({"main": 1}, display=False) == ""
    assert capsys.readouterr().out == ""


def test_vessel_structure(capsys: pytest.CaptureFixture) -> None:
    vessel = {
        "name": "My ship",
        "L": 76.2,
        "big": np.float64(1234567.891),
        "one": np.array([[2]]),
        "r": [1, 2.5, -np.inf, np.pi],
        "c": np.array([[1], [2]]),
        "e": np.zeros((0, 0)),
        "M": np.array([[1, 0], [0, 1000]]),
        "cube": np.zeros((2, 2, 2)),
        "flag": True,
        "main": {"Lpp": 1},
        "cell": [np.zeros(2), np.zeros(3)],
    }
    text = displayVesselStructure(vessel)
    assert capsys.readouterr().out == text
    lines = [line.rstrip() for line in text.splitlines()]
    assert lines == [
        "Vessel Parameters:",
        "Field                Value",
        "-------------------- ----------",
        "name                 My ship",
        "L                    76.2",
        "big                  1.23457e+06",
        "one                  2",
        "r                    [1 2.5 -Inf 3.14159265358979]",
        "c                    [1;2]",
        "e",
        "M",
        "      1      0",
        "      0   1000",
        "cube                 [Complex Value]",
        "flag                 [Complex Value]",
        "main                 [Complex Value]",
        "cell                 [Complex Value]",
    ]
    displayVesselStructure(vessel, display=False)
    assert capsys.readouterr().out == ""


def test_vehicle_particulars(tmp_path: Path) -> None:
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    image = pytest.importorskip("matplotlib.image")
    photo = tmp_path / "photo.png"
    image.imsave(photo, np.zeros((4, 8, 3)))
    out = displayVehicleData(
        "Ship_1",
        ["Length", "76 m", "Max speed", "7 m/s"],
        photo,
        figNo=3,
        basename=tmp_path / "ship",
        display=False,
    )
    assert list(out) == [3]
    assert (tmp_path / "ship_fig3.png").exists()
    heading, table = [text.get_text() for text in out[3].texts]
    assert heading == "MSS Toolbox\nShip_1"
    assert table.splitlines()[1] == f"{'Max speed':<25} : 7 m/s"
    assert len(out[3].axes[0].images) == 1


def test_a_missing_image_is_reported() -> None:
    pytest.importorskip("matplotlib")
    out = displayVehicleData("Boat", {"Length": "1 m"}, "no.jpg", display=False)
    assert out[1].axes[0].texts[0].get_text() == "Image not found:\nno.jpg"
    large = displayVehicleData("Boat", {}, largePhoto=True, display=False)
    assert not large[1].axes  # no image asked for
    assert tuple(large[1].get_size_inches()) == (6.6, 6.0)
    with pytest.raises(ValueError, match="a value for each name"):
        displayVehicleData("Boat", ["Length"], display=False)


@pytest.mark.skipif(not FIGS.exists(), reason="submodule not checked out")
def test_the_images_of_mss_are_found_by_name() -> None:
    pytest.importorskip("matplotlib")
    out = displayVehicleData("REMUS", {}, "remus100.jpg", display=False)
    assert len(out[1].axes[0].images) == 1
