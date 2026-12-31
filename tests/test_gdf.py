"""The WAMIT geometry files."""

from pathlib import Path

import numpy as np
import pytest
from golden_utils import assert_matches, load

from msspy.hydro.gdf import (
    gdf2body,
    gdf_edit,
    gdf_waterline,
    plot_panel,
    plot_tecplot,
    plot_wamitgdf,
    plot_wamitidf,
    plotGdf2body,
    plotGdf_edit,
    plotGdf_waterline,
    read_gdf,
)

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")
plt = pytest.importorskip("matplotlib.pyplot")

TANKER = Path(__file__).parents[1] / "upstream/MSS/HYDRO/vessels_wamit/tanker_wamitData"
needs_tanker = pytest.mark.skipif(
    not (TANKER / "tanker.gdf").exists(), reason="submodule not checked out"
)


def write(path: Path, quads: list, per_line: int = 12, isy: int = 1) -> Path:
    lines = ["Test hull", "1.0 9.80665  ULEN GRAV", f"0 {isy}  ISX ISY"]
    lines.append(f"{len(quads)}  NPAN")
    for row in np.reshape(quads, (-1, per_line)):
        lines.append(" ".join(f"{value:.6f}" for value in row))
    path.write_text("\n".join(lines) + "\n")
    return path


def wall(bottom: float, top: float) -> list:
    """A vertical panel 10 m long, 4 m to starboard of the centre line."""
    return [[0, 4, bottom], [10, 4, bottom], [10, 4, top], [0, 4, top]]


def area_and_normal(panel: np.ndarray) -> tuple[float, np.ndarray]:
    v = panel.reshape(4, 3)
    normal = np.cross(v[1] - v[0], v[2] - v[0]) + np.cross(v[2] - v[0], v[3] - v[0])
    return np.linalg.norm(normal) / 2, normal / np.linalg.norm(normal)


@pytest.mark.parametrize("per_line", [12, 3])
def test_both_layouts_are_read(tmp_path: Path, per_line: int) -> None:
    write(tmp_path / "hull.gdf", [wall(-3, 0), wall(0, 2)], per_line)
    data = read_gdf(tmp_path / "hull")  # the suffix is optional
    assert data["panels"].shape == (2, 12)
    assert (data["ULEN"], data["GRAV"], data["ISX"], data["ISY"]) == (1, 9.80665, 0, 1)
    np.testing.assert_array_equal(data["panels"][0], np.ravel(wall(-3, 0)))


@pytest.mark.parametrize(
    "text",
    [
        "short\n",
        "higher order\n1 9.81\n1 1\n6 -10  NPATCH IGDEF\n2\n",
        "too few numbers\n1 9.81\n0 1\n2\n0 0 0 1 0 0\n",
        "words\n1 9.81\n0 1\n1\nthis is not a panel\n",
    ],
)
def test_other_files_are_rejected(tmp_path: Path, text: str) -> None:
    (tmp_path / "bad.gdf").write_text(text)
    with pytest.raises(ValueError, match=r"bad\.gdf"):
        read_gdf(tmp_path / "bad.gdf")


def test_gdf2body_moves_the_origin_and_sets_gravity(tmp_path: Path) -> None:
    write(tmp_path / "hull.gdf", [wall(-3, 0)])
    out = gdf2body(tmp_path / "hull", "veres", g=9.5, CG=[1, 2, 3])
    assert out["filename"] == tmp_path / "hullCG.gdf"
    moved = np.reshape(wall(-3, 0), (4, 3)) - [1, 2, 3]
    np.testing.assert_allclose(out["panels"].reshape(4, 3), moved)
    saved = read_gdf(out["filename"])
    assert saved["GRAV"] == 9.5
    np.testing.assert_allclose(saved["panels"], out["panels"], atol=1e-6)
    assert set(plotGdf2body(out, display=False)) == {1}


def test_gdf2body_of_a_seaway_file(tmp_path: Path) -> None:
    points = "\n".join(f"{x} {y} {z}" for x, y, z in wall(-3, 0))
    text = f"a\nb\nc\nd\n1.0 9.81\n0 1\n1\n{points}\n"
    (tmp_path / "sea.gdf").write_text(text)
    out = gdf2body(tmp_path / "sea.gdf", "seaway", Lpp=30)
    # as upstream, x is moved by Lpp/2 - min(x)
    np.testing.assert_allclose(out["panels"][0, 0::3], [-15, -5, -5, -15])
    assert out["g"] == pytest.approx(9.81, abs=0.02)
    assert out["ISY"] == 1
    assert (tmp_path / "seaCG.gdf").read_text().splitlines()[
        4
    ] == f" 1  {out['g']:.10g}"


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ({"code": "other"}, "veres"),
        ({"code": "seaway"}, "Lpp"),
        ({"code": "veres", "CG": [1, 2]}, "3 coordinates"),
    ],
)
def test_gdf2body_checks_its_arguments(arguments: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        gdf2body("none", **arguments)


def test_gdf_edit_closes_the_waterline(tmp_path: Path) -> None:
    left = [[0, 4, -3], [10, 4, -3], [10, 4, 0.02], [0, 4, 0]]
    right = [[10, 4, -3], [20, 4, -3], [20, 4, 0], [10.05, 4.02, -0.01]]
    write(tmp_path / "hull.gdf", [left, right])
    out = gdf_edit(tmp_path / "hull")
    assert out["filename"] == tmp_path / "hullnew.gdf"
    new = out["panels"].reshape(2, 4, 3)
    np.testing.assert_array_equal(new[0, 2], new[1, 3])  # now one point
    np.testing.assert_array_equal(new[:, :2], out["original"].reshape(2, 4, 3)[:, :2])
    assert read_gdf(out["filename"])["panels"].shape == (2, 12)
    assert set(plotGdf_edit(out, display=False)) == {1, 2, 3, 4}


def test_gdf_waterline_matches_octave(tmp_path: Path) -> None:
    for case in load("waterline_case"):
        quads, draft, every = case["args"]
        if isinstance(quads, str):
            if not (TANKER / "tanker.gdf").exists():
                continue  # submodule not checked out
            (tmp_path / "hull.gdf").write_bytes((TANKER / "tanker.gdf").read_bytes())
        else:
            write(tmp_path / "hull.gdf", quads)
        out = gdf_waterline(tmp_path / "hull", draft)
        panels, count = case["out"]
        assert len(out["panels"]) == count
        assert_matches(out["panels"][::every], np.reshape(panels, (-1, 12)))
        written = read_gdf(out["filename"])["panels"]
        np.testing.assert_array_equal(written, out["panels"])


def test_gdf_waterline_keeps_the_area_below_water(tmp_path: Path) -> None:
    # z = 0 cuts this trapezium into 50 m2 below and the rest above
    panel = [[0, 4, -5], [10, 4, -5], [10, 4, 5], [0, 4, -1]]
    write(tmp_path / "hull.gdf", [panel])
    out = gdf_waterline(tmp_path / "hull", draft=5)
    total = sum(area_and_normal(new)[0] for new in out["panels"])
    # the sloping edge meets z = 0 where x = 10 / 6
    assert total == pytest.approx(50 - (10 / 6) * 1 / 2)
    assert set(plotGdf_waterline(out, display=False)) == {1, 2}


@pytest.mark.parametrize("draft", [0, -1, np.inf, [1, 2]])
def test_gdf_waterline_needs_a_positive_draft(tmp_path: Path, draft: object) -> None:
    write(tmp_path / "hull.gdf", [wall(0, 2)])
    with pytest.raises(ValueError, match="draft"):
        gdf_waterline(tmp_path / "hull", draft)


def test_gdf_waterline_needs_convex_panels(tmp_path: Path) -> None:
    zigzag = [[0, 4, -5], [10, 4, 5], [20, 4, -5], [30, 4, 5]]
    write(tmp_path / "hull.gdf", [zigzag])
    with pytest.raises(ValueError, match="convex"):
        gdf_waterline(tmp_path / "hull", draft=5)


def test_plotGdf_waterline_mirrors_in_x_and_y(tmp_path: Path) -> None:
    text = write(tmp_path / "hull.gdf", [wall(-3, 2)]).read_text()
    (tmp_path / "hull.gdf").write_text(text.replace("0 1  ISX", "1 1  ISX"))
    out = gdf_waterline(tmp_path / "hull", draft=2)
    drawn = plotGdf_waterline(out, display=False)
    assert [len(f.axes[0].collections[0]._faces) for f in drawn.values()] == [4, 4]


@needs_tanker
def test_the_tanker_is_plotted_with_its_waterline(tmp_path: Path) -> None:
    out = plot_wamitgdf(
        TANKER / "tanker",
        waterline=1,
        basename=tmp_path / "tanker",
        display=False,
    )
    assert set(out) == {1, 2}
    assert (tmp_path / "tanker_fig2.png").exists()
    (hull,) = out[1].axes[0].collections
    assert len(hull._faces) == 2 * 2375  # both sides, since ISY = 1
    assert out[1].axes[0].get_title().endswith("tanker.gdf")
    half = plot_wamitgdf(TANKER / "tanker.gdf", half=1, figno=4, display=False)
    assert len(half[4].axes[0].collections[0]._faces) == 2375


@needs_tanker
def test_the_free_surface_of_the_tanker_is_plotted() -> None:
    (figure,) = plot_wamitidf(TANKER / "tanker", display=False).values()
    assert len(figure.axes[0].collections[0]._faces) == 2 * 4589


@needs_tanker
def test_the_tanker_below_a_smaller_draft(tmp_path: Path) -> None:
    data = read_gdf(TANKER / "tanker")
    copy = tmp_path / "tanker.gdf"
    copy.write_bytes((TANKER / "tanker.gdf").read_bytes())
    out = gdf_waterline(copy, draft=7)
    assert len(out["panels"]) < len(data["panels"])
    assert out["panels"][:, 2::3].max() <= 0
    assert out["panels"][:, 2::3].min() == pytest.approx(-7)


def test_a_tecplot_file_is_plotted(tmp_path: Path) -> None:
    rows = "\n".join(f"{x} {y} {z}" for x, y, z in wall(-3, 0))
    (tmp_path / "semi_pan.dat").write_text(f"zone t=\n{rows}\n")
    out = plot_tecplot(tmp_path / "semi_pan", figno=3, display=False)
    assert len(out[3].axes[0].collections[0]._faces) == 1
    (tmp_path / "bad.dat").write_text("1 2 3 4\n")
    with pytest.raises(ValueError, match="panels of 4 points"):
        plot_tecplot(tmp_path / "bad", display=False)


def test_single_panels_are_added_to_the_axes() -> None:
    panels = [np.ravel(wall(-3, 0)), np.ravel(wall(0, 2))]
    axes = plot_panel(0, panels)
    plot_panel(1, panels, "r", axes)
    assert len(axes.collections) == 2
    low, high = axes.get_zlim()
    assert low <= -3 and high >= 2  # both are in view
    plt.close("all")
