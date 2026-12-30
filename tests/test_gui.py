"""The setup window of ``SIMhydroVessel``.

The settings and their checks need no screen. The tests of the window are
skipped without Tkinter or a screen; ``xvfb-run pytest`` gives them one.
"""

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from scipy.io import savemat

from msspy import __main__ as cli
from msspy.craft.hydrovessel_sim import _modal_table, runCase
from msspy.hydro import gui
from msspy.hydro.config import hydroVesselConfig
from msspy.hydro.vessels import DATA, loadVessel

FILES = sorted(path.name for path in DATA.glob("*.mat"))


def configuration(file: str = "supply.mat", **texts: str) -> dict:
    """The configuration of the default settings, with some boxes changed."""
    shown = gui._texts(hydroVesselConfig(file, True)) | texts
    return gui._configuration(file, shown, "JONSWAP", True, "DPsystem")


def assert_same(found: Any, expected: Any) -> None:
    if isinstance(expected, dict):
        assert found.keys() == expected.keys()
        for key, value in expected.items():
            assert_same(found[key], value)
    elif isinstance(expected, str | bool):
        assert found == expected
    else:
        np.testing.assert_allclose(found, expected, rtol=1e-11)


@pytest.mark.parametrize("file", FILES)
def test_unchanged_boxes_give_the_default_settings(file: str) -> None:
    expected = hydroVesselConfig(file, True)
    found = gui._configuration(
        file,
        gui._texts(expected),
        expected["environment"]["spectrumType"],
        expected["environment"]["spreadingFlag"],
        expected["control"]["mode"],
    )
    assert_same(found, expected)


def test_angles_are_typed_in_degrees() -> None:
    texts = gui._texts(hydroVesselConfig("supply.mat", True))
    assert texts["beta_wave"] == "140"
    assert texts["eta_ref_after"] == "[0 0 40]"
    cfg = configuration(
        beta_wave="90", eta="1 2 3, 10; 20 [30]", r_max="3", eta_ref="[4 5 90]"
    )
    assert cfg["environment"]["beta_wave"] == pytest.approx(np.pi / 2)
    np.testing.assert_allclose(cfg["initial"]["eta"][:3], [1, 2, 3])
    np.testing.assert_allclose(np.rad2deg(cfg["initial"]["eta"][3:]), [10, 20, 30])
    assert cfg["control"]["heading"]["r_max"] == pytest.approx(np.deg2rad(3))
    assert cfg["control"]["dp"]["eta_ref"][2] == pytest.approx(np.pi / 2)
    assert cfg["control"]["mode"] == "DPsystem"


@pytest.mark.parametrize(
    ("box", "text", "message"),
    [
        ("Hs", "", "Hs must be a finite scalar"),
        ("Hs", "1 2", "Hs must be a finite scalar"),
        ("Vc", "inf", "Vc must be a finite scalar"),
        ("nu", "[0 0 0]", "initial nu must be 6 finite values"),
        ("eta", "[0 0 0 a 0 0]", "initial eta must be 6 finite values"),
        ("h", "0.2", "integration step"),
        ("T_final", "0", "simulation time"),
        ("setpointChangeTime", "-1", "setpoint change time"),
        ("w0", "0", "Hs and w0"),
        ("Vc", "-1", "current speed"),
        ("numFreqIntervals", "50", "above 50"),
        ("numFreqIntervals", "60.5", "above 50"),
        ("numDirections", "15", "above 15"),
        ("T_f", "0", "DP tuning"),
        ("heading_zeta", "-1", "heading-controller"),
        ("aperiodic", "[1 0 1]", "Time constants"),
        ("nonlinear", "[0 -1 0]", "Time constants"),
    ],
)
def test_bad_settings(box: str, text: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        configuration(**{box: text})


def test_underwater_vehicles_have_four_time_constants() -> None:
    cfg = configuration("remus100.mat")
    assert len(cfg["damping"]["T_1236"]) == 4
    assert len(cfg["damping"]["delta_zeta_45"]) == 2


@pytest.mark.parametrize(
    ("config", "name"),
    [
        ({"output_filename": "a.mat", "body_name": "b"}, "a.mat"),
        ({"body_name": "hull"}, "hull.mat"),
    ],
)
def test_case_export(config: dict, name: str, tmp_path: Path) -> None:
    case = tmp_path / "myCase" / "config.json"
    case.parent.mkdir()
    case.write_text(json.dumps(config))
    assert gui._capytaineCaseExport(case) == (case.parent / name, "myCase")


@pytest.mark.parametrize(
    ("config", "message"),
    [
        ([1], "JSON object"),
        ({"body_name": " "}, "output_filename or body_name"),
        ({"output_filename": "a.txt"}, "MAT-file name"),
        ({"output_filename": "../a.mat"}, "MAT-file name"),
    ],
)
def test_bad_cases(config: object, message: str, tmp_path: Path) -> None:
    case = tmp_path / "config.json"
    case.write_text(json.dumps(config))
    with pytest.raises(ValueError, match=message):
        gui._capytaineCaseExport(case)


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ({"other": 1}, "does not contain a vessel"),
        ({"vessel": 1.0}, "does not contain a vessel"),
        ({"vessel": {"main": 1.0, "A": 1.0}}, "missing vessel field.*MRB"),
    ],
)
def test_bad_vessel_files(content: dict, message: str, tmp_path: Path) -> None:
    path = tmp_path / "bad.mat"
    savemat(path, content)
    with pytest.raises(ValueError, match=message):
        gui._loadHydroVesselFile(path)


def test_a_run_of_the_window(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    plt = pytest.importorskip("matplotlib.pyplot")
    plt.switch_backend("Agg")
    monkeypatch.setattr(plt, "show", lambda: None)
    vessel = loadVessel("supply.mat") | {"matFile": "supply.mat"}
    cfg = configuration(T_final="1")
    first = runCase(vessel, cfg)
    second = runCase(vessel, cfg, first)  # replaces the figures of the first
    assert list(second) == [1, 2, 3, 4, 5, 6]
    assert set(plt.get_fignums()) == {figure.number for figure in second.values()}
    text = capsys.readouterr().out
    assert "Vessel MAT-file: supply.mat" in text
    assert "Heave, w3" in text and "VESSEL MAIN CHARACTERISTICS" in text
    plt.close("all")


def test_the_modes_of_a_submerged_vehicle() -> None:
    vessel = {"M": np.eye(6), "D": np.eye(6), "G": np.diag([0, 0, 0, 1, 1, 0.0])}
    text = _modal_table(vessel)
    assert "Heave, T3" in text and "Heave, w3" not in text


@pytest.fixture
def window(monkeypatch: pytest.MonkeyPatch) -> Iterator[Any]:
    """A window whose dialogs are recorded, and figures that are not shown."""
    tkinter = pytest.importorskip("tkinter")
    try:
        tkinter.Tk().destroy()
    except tkinter.TclError:
        pytest.skip("no screen")
    matplotlib = pytest.importorskip("matplotlib")
    import matplotlib.pyplot as plt

    plt.switch_backend("Agg")
    monkeypatch.setattr(plt, "show", lambda: None)
    monkeypatch.setattr(matplotlib, "use", lambda name: None)
    runs: list = []
    made = gui._SetupWindow(lambda vessel, cfg: runs.append((vessel, cfg)))
    made.runs = runs
    made.dialogs = []
    for kind in ("showerror", "showinfo"):
        monkeypatch.setattr(
            made.messagebox,
            kind,
            lambda title, message, **kwargs: made.dialogs.append((title, message)),
        )
    yield made
    if not made.closed:
        made.close()
    plt.close("all")


def states(window: Any) -> set:
    widgets = [window.buttonRun, window.buttonCheck, window.buttonHydrodynamics]
    return {str(widget.cget("state")) for widget in widgets}


def test_the_settings_need_a_vessel(window: Any) -> None:
    assert states(window) == {"disabled"}
    window.open(DATA / "supply.mat")
    assert states(window) == {"normal"}
    assert window.texts["Hs"].get() == "2"
    assert window.controller.get() == "Heading autopilot"
    assert "supply.mat" in window.root.title()


def test_run_passes_the_edited_settings(window: Any) -> None:
    window.open(DATA / "remus100.mat")
    window.texts["Hs"].set("0.5")
    window.spectrum.set("Torsethaugen")
    window.controller.set("DP control system")
    window.run()
    ((vessel, cfg),) = window.runs
    assert cfg["environment"]["Hs"] == 0.5
    assert cfg["environment"]["spectrumType"] == "Torsethaugen"
    assert cfg["control"]["mode"] == "DPsystem"
    assert vessel["matFile"] == str(DATA / "remus100.mat")
    assert vessel["kappa_4"] == cfg["damping"]["nonlinear_456"][0]
    assert states(window) == {"normal"} and not window.dialogs


def test_errors_are_shown(window: Any, tmp_path: Path) -> None:
    window.open(tmp_path / "none.mat")
    window.open(tmp_path / "notes.txt")
    assert [title for title, _ in window.dialogs] == ["Unable to load vessel"] * 2
    assert states(window) == {"disabled"}

    window.dialogs.clear()
    window.open(DATA / "supply.mat")
    window.texts["h"].set("1")
    window.run()
    assert window.dialogs[-1][0] == "Invalid configuration" and not window.runs

    def fail(vessel: dict, cfg: dict) -> None:
        raise ValueError("diverged")

    window.texts["h"].set("0.02")
    window.runSimulation = fail
    window.run()
    assert window.dialogs[-1] == ("Simulation failed", "diverged")
    assert states(window) == {"normal"}

    window.selectedMatFile = str(tmp_path / "gone.mat")
    window.check()
    window.plot()
    assert [title for title, _ in window.dialogs[-2:]] == [
        "Unable to check vessel",
        "Unable to plot hydrodynamics",
    ]


def test_check_and_plot(window: Any) -> None:
    window.open(DATA / "supply.mat")
    window.check()
    title, text = window.dialogs[-1]
    assert title == "Vessel MAT-file check" and text.startswith("supply.mat")
    window.plot()
    numbers = list(window.hydroFigures)
    window.plot()  # replaces the figures
    assert list(window.hydroFigures) == numbers and 101 in numbers


def test_browse(window: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    chosen: list = [""]
    monkeypatch.setattr(
        window.filedialog, "askopenfilename", lambda **kwargs: chosen[0]
    )
    window.browse()  # cancelled
    assert window.selectedMatFile == ""

    case = tmp_path / "buoy" / "config.json"
    case.parent.mkdir()
    case.write_text(json.dumps({"body_name": "buoy"}))
    chosen[0] = str(case)
    window.browse()
    assert "Export missing" in window.status.get() and states(window) == {"disabled"}

    (case.parent / "buoy.mat").write_bytes((DATA / "supply.mat").read_bytes())
    window.browse()
    assert window.status.get() == "buoy\nMAT-file: buoy.mat"
    assert states(window) == {"normal"}


def test_view_geometry(window: Any, tmp_path: Path) -> None:
    def state() -> str:
        return str(window.buttonGeometry.cget("state"))

    window.open(DATA / "supply.mat")  # a vessel file has no geometry
    assert state() == "disabled"

    case = tmp_path / "buoy" / "config.json"
    case.parent.mkdir()
    case.write_text(json.dumps({"body_name": "buoy", "geometry_file": "hull.gdf"}))
    window.open(case)  # without its export, only the geometry can be viewed
    assert state() == "normal" and states(window) == {"disabled"}
    window.viewGeometry()
    title, message = window.dialogs[-1]
    assert title == "Unable to view hull geometry" and "hull.gdf" in message

    (case.parent / "hull.gdf").write_text(
        "title\n1 9.81\n0 0\n1\n0 0 0\n1 0 0\n1 1 -1\n0 1 -1\n"
    )
    window.dialogs.clear()
    window.viewGeometry()
    figure = window.geometryFigures[1]
    window.viewGeometry()  # replaces the figure
    assert window.geometryFigures[1] is not figure and not window.dialogs

    window.open(DATA / "supply.mat")
    assert state() == "disabled"


def test_closing_while_it_runs(window: Any) -> None:
    window.open(DATA / "supply.mat")
    window.runSimulation = lambda vessel, cfg: window.close()
    window.run()
    assert window.closed and not window.dialogs


def test_the_command_opens_the_window(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    opened: list = []

    class Window:
        def __init__(self, runSimulation: object) -> None:
            self.root = self

        def mainloop(self) -> None:
            opened.append(True)

    monkeypatch.setattr(gui, "_SetupWindow", Window)
    assert cli.main(["guiSIMhydroVessel"]) == 0 and opened

    def no_screen(runSimulation: object) -> None:
        raise RuntimeError("Cannot open a window: no display")

    monkeypatch.setattr(gui, "_SetupWindow", no_screen)
    assert cli.main(["guiSIMhydroVessel"]) == 2
    assert "Cannot open a window" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        cli.main(["guiSIMhydroVessel", "--help"])
    assert "setup window" in capsys.readouterr().out
