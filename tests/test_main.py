"""The command line of ``python -m msspy``."""

import importlib
import inspect
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from msspy import __main__ as cli
from msspy import craft

FOUND = cli.programs()
SIMULATIONS = [name for name, found in FOUND.items() if found[0] == "Simulations"]

# Examples and demos without figures
NO_FIGURES = {
    "exINS_AHRS",
    "exINS_Euler",
    "exINS_MEKF",
    "exAUVHydrostatics",
    "exBoxShapedShip",
    "exLQR",
    "exLQtrack",
    "exObsCtr",
    "exQuest",
    "exRegularWaveEstimation",
    "exShipHydrostatics",
}


def test_every_simulation_example_and_demo_is_listed(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert cli.main([]) == 0
    text = capsys.readouterr().out
    for heading in ("Simulations:", "Examples:", "Demos:", "Windows:"):
        assert heading in text
    for name in FOUND:
        assert f"\n  {name} " in text
    headings = [heading for heading, _, _ in FOUND.values()]
    assert headings.count("Simulations") == 26
    assert headings.count("Demos") == 6
    assert "compareVessel" not in FOUND


@pytest.mark.parametrize(
    "name", [name for name, found in FOUND.items() if found[0] != "Windows"]
)
def test_every_program_has_help_and_its_figures(
    name: str, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as stop:
        cli.main([name, "--help"])
    assert stop.value.code == 0
    text = capsys.readouterr().out
    assert "--basename" in text and "--no-display" in text
    pytest.importorskip("matplotlib")
    if name != "ManDemo":
        plot = craft.plot_function(name, function_of(name), {})
        assert (plot is None) == (name in NO_FIGURES)


def function_of(name: str) -> Callable[..., Any]:
    """The function that a program calls."""
    return FOUND[name][2].args[0]


def keywords_of(name: str, *argv: str) -> dict:
    """The arguments with which a program calls its function."""
    settings = FOUND[name][2].keywords["settings"]
    args = vars(craft.parser_of(name, function_of(name), settings).parse_args(argv))
    del args["basename"], args["display"]
    args.pop("animate", None)  # only for the programs with an animation
    return craft.arguments_of(name, settings, args)


@pytest.mark.parametrize("name", SIMULATIONS)
def test_settings_are_arguments_of_the_simulation(name: str) -> None:
    keywords = keywords_of(name)
    assert set(keywords) <= set(inspect.signature(function_of(name)).parameters)


@pytest.mark.parametrize("name", SIMULATIONS)
def test_every_option_of_a_simulation_is_described(name: str) -> None:
    function = function_of(name)
    _, entries = craft.docstring_of(function)
    arguments = [a for a in inspect.signature(function).parameters if a != "rng"]
    assert list(entries) == arguments
    assert all(entries.values())


def test_help_describes_the_options(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        cli.main(["SIMremus100", "--help"])
    text = capsys.readouterr().out
    assert "2: unit quaternions" in text
    assert "default: 2.44346 (140 deg)" in text
    assert "Parameters" not in text  # shown with the options instead
    assert "Fields:" in text


def test_help_leaves_the_matlab_documentation_out(
    capsys: pytest.CaptureFixture[str],
) -> None:
    function = function_of("SIMremus100")
    assert craft.MATLAB_HEADING in inspect.getdoc(function)
    with pytest.raises(SystemExit):
        cli.main(["SIMremus100", "--help"])
    text = capsys.readouterr().out
    assert "MATLAB documentation" not in text and "Original author" not in text


def test_options_are_passed_to_the_function() -> None:
    keywords = keywords_of(
        "SIMremus100",
        *["--T-final", "2", "--ControlFlag", "1", "--beta-wave", "0.5"],
        *["--currentModel", "constant", "--seed", "3"],
    )
    rng = keywords.pop("rng")
    assert rng.random() == np.random.default_rng(3).random()
    assert keywords["T_final"] == 2.0
    assert keywords["ControlFlag"] == 1
    assert keywords["beta_wave"] == 0.5
    assert keywords["currentModel"] == "constant"
    assert "KinematicsFlag" not in keywords  # the default of the function


def test_settings_of_the_command_line() -> None:
    assert keywords_of("SIMfrigate") == {}
    assert keywords_of("SIMotter")["wavesEnabled"] is True
    assert keywords_of("SIMotter", "--no-wavesEnabled")["wavesEnabled"] is False
    # the same waves as MATLAB, unless a seed is given
    waves = keywords_of("SIMblueROV2")["rng"]
    np.testing.assert_array_equal(
        waves.random(3), np.random.RandomState(1).random_sample(3)
    )
    seeded = keywords_of("SIMblueROV2", "--seed", "4")["rng"]
    assert seeded.random() == np.random.default_rng(4).random()
    factory = keywords_of("exManeuveringModel", "--seed", "2")["rng"]
    assert factory().random() == factory().random()
    assert keywords_of("exPlotRAO", "--headings", "0", "90") == {"headings": [0, 90]}


def test_hydrovessel_takes_the_name_of_a_vessel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = importlib.import_module("msspy.craft.hydrovessel_sim")
    calls = []
    monkeypatch.setattr(module, "SIMhydroVessel", lambda cfg, rng: calls.append(cfg))
    keywords = keywords_of("SIMhydroVessel", "--vessel", "s175.mat", "--T-final", "3")
    function_of("SIMhydroVessel")(**keywords)
    assert calls[0]["simulation"]["T_final"] == 3


def test_run_without_figures_prints_the_output(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert cli.main(["exAUVHydrostatics", "--phi", "0.1", "--theta", "0.2"]) == 0
    assert capsys.readouterr().out
    # a simulation without display or files needs no figures either
    assert cli.main(["SIMfrigate", "--T-final", "1", "--no-display"]) == 0
    assert "time: array of shape" in capsys.readouterr().out
    assert cli.main(["exRegularWaveEstimation", "--no-display"]) == 0
    assert "0:" in capsys.readouterr().out


@pytest.mark.parametrize(
    "argv, figures",
    [
        (["SIMfrigate", "--T-final", "1"], [1]),
        (["exMDS"], [1]),
        (["ManDemo", "--demo", "3"], [1, 2]),
        (["StabDemo", "--maneuver", "1", "--N", "100"], [1]),
    ],
)
def test_figures_are_saved(
    argv: list[str],
    figures: list[int],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    pytest.importorskip("matplotlib").use("Agg")
    basename = tmp_path / "out" / "figure"
    assert cli.main([*argv, "--basename", str(basename), "--no-display"]) == 0
    text = capsys.readouterr().out
    for number in figures:
        assert f"saved {basename}_fig{number}.png" in text
        assert basename.with_name(f"figure_fig{number}.png").is_file()


def test_errors(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["SIMfrigat"]) == 2
    assert "SIMfrigate" in capsys.readouterr().err
    assert cli.main(["exWOPC", "--flag", "7"]) == 2
    assert "flag must be 0 or 1" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        cli.main(["StabDemo"])  # --maneuver is required


@pytest.mark.parametrize(
    "module, argv, expected",
    [
        ("msspy", [], "SIMremus100"),
        ("msspy.craft.auv_sim", ["SIMremus100", "--help"], "--T-final"),
        ("msspy.craft.hydrovessel_sim", ["SIMhydroVessel", "--help"], "--vessel"),
        ("msspy.ins.sim", [], "python -m msspy.ins.sim NAME"),
    ],
)
def test_python_m_runs_the_command_line(
    module: str, argv: list[str], expected: str
) -> None:
    result = subprocess.run(
        [sys.executable, "-m", module, *argv],
        capture_output=True,
        text=True,
        check=True,
    )
    assert expected in result.stdout
    assert not result.stderr


def test_a_module_lists_its_simulations(capsys: pytest.CaptureFixture[str]) -> None:
    name = "msspy.craft.auv_sim"
    importlib.import_module(name)
    assert craft.run_module(name, []) == 0
    assert "SIMdsrv, SIMlauvMarie, SIMnpsauv, SIMremus100" in capsys.readouterr().out
    assert craft.run_module(name, ["SIMfrigate"]) == 2
