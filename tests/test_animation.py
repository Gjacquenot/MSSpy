"""The animations that replay the simulations."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from msspy import __main__ as cli
from msspy.craft import ship_sim, snake_sim
from msspy.library.animation import animateShip

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")
plt = pytest.importorskip("matplotlib.pyplot")
Image = pytest.importorskip("PIL.Image")  # installed with Matplotlib

# Some tests only look at an animation, without drawing it on a screen
pytestmark = pytest.mark.filterwarnings("ignore:Animation was deleted")


def frames(path: Path) -> int:
    with Image.open(path) as image:
        return image.n_frames


def hull_heading(animation: Any, frame: int) -> float:
    """The direction of the bow drawn at ``frame``, clockwise from North."""
    animation._func(frame)
    (ship,) = animation._fig.axes[0].patches
    east, north = ship.get_xy()[0] - ship.get_xy()[:5].mean(axis=0)
    return np.arctan2(east, north)


def test_the_ship_points_along_the_path_or_to_psi() -> None:
    north, east = [0, 1, 2], [0, 1, 2]
    along = animateShip(north, east, display=False)
    assert hull_heading(along, 1) == pytest.approx(np.pi / 4)
    given = animateShip(north, east, psi=[0, np.pi / 2, 0], display=False)
    assert hull_heading(given, 1) == pytest.approx(np.pi / 2)


def test_a_long_path_is_downsampled_as_in_matlab(tmp_path: Path) -> None:
    path = np.linspace(0, 100, 900)
    animation = animateShip(path, path, basename=tmp_path / "ship", display=False)
    assert len(list(animation.new_frame_seq())) == 180  # every 5th of 900
    assert frames(tmp_path / "ship_anim.gif") > 100  # equal frames are merged


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (([0, 1], [0]), "same length"),
        (([0], [0]), "at least 2"),
    ],
)
def test_bad_paths_are_rejected(arguments: tuple, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        animateShip(*arguments, display=False)
    with pytest.raises(ValueError, match="length of the path"):
        animateShip([0, 1], [0, 1], psi=[0], display=False)


@pytest.mark.parametrize("name", ["SIMclarke83", "SIMnavalvessel"])
def test_ship_simulations_are_replayed(name: str, tmp_path: Path) -> None:
    data = getattr(ship_sim, name)(T_final=2)
    animate = getattr(ship_sim, f"animate{name}")
    animation = animate(data, basename=tmp_path / name, display=False)
    assert frames(tmp_path / f"{name}_anim.gif") > 1
    assert animation._fig.axes[0].get_title() == f"{name} at 2 s"


def test_the_eelume_is_replayed_every_two_seconds(tmp_path: Path) -> None:
    data = snake_sim.SIMeelume(T_final=5)
    animation = snake_sim.animateSIMeelume(data, tmp_path / "eel", display=False)
    assert list(animation.new_frame_seq()) == [0, 1, 2, 3]  # 0, 2, 4 and 5 s
    assert frames(tmp_path / "eel_anim.gif") > 1
    axes = animation._fig.axes[0]
    bottom, top = axes.get_zlim()
    assert bottom > top  # Down points downwards


def test_command_line_saves_the_animation_with_the_figures(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    base = tmp_path / "clarke"
    argv = ["SIMclarke83", "--T-final", "2", "--animate", "--no-display"]
    assert cli.main([*argv, "--basename", str(base)]) == 0
    text = capsys.readouterr().out
    assert f"saved {base}_anim.gif" in text and f"saved {base}_fig1.png" in text
    assert frames(tmp_path / "clarke_anim.gif") > 1


def test_the_animation_opens_with_the_figures(monkeypatch: pytest.MonkeyPatch) -> None:
    waits = []  # whether each call of show would wait for the windows
    monkeypatch.setattr(plt, "show", lambda: waits.append(not plt.isinteractive()))
    assert cli.main(["SIMclarke83", "--T-final", "2", "--animate"]) == 0
    assert waits == [False, True]
    plt.close("all")


@pytest.mark.parametrize(
    ("name", "animated"), [("SIMeelume", True), ("SIMfrigate", False)]
)
def test_help_offers_animate_where_there_is_one(
    name: str, animated: bool, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit):
        cli.main([name, "--help"])
    assert ("--animate" in capsys.readouterr().out) == animated
