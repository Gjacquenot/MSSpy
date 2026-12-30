"""The geometry viewer of MSS-Capytaine cases, on small made-up hulls."""

import json
import struct
from pathlib import Path

import numpy as np
import pytest
from scipy.io import savemat

from msspy.hydro.geometry import (
    plotVesselGeometry,
    readCapytaineMesh,
    readVesselGeometry,
)

# Three stations from the keel to the waterline, z down.
CSV = "x_m,z_m,half_breadth_m\n" + "".join(
    f"{x},1,0\n{x},0.5,0.4\n{x},0,0.5\n" for x in (-1, 0, 1)
)
# A four-line comment, Lpp, then identifier, x, n and n lines "y height".
MGF = "a\nb\nc\nd\n10\n" + "".join(
    f"{i}\n{x}\n3\n0 0\n1 1\n1 3\n" for i, x in enumerate((-4, 0, 4), 1)
)
# One quadrilateral of the quarter x > 0, y > 0, z up, with both symmetries.
GDF = "title\n1 9.81\n1 1\n1\n1 0 0\n2 0 0\n2 1 -1\n1 1 -1\n"
TRIANGLE = [[0, 0, 0], [1, 0, 0], [0, 1, 0.5]]
ASCII_STL = (
    "solid s\nfacet normal 0 0 1\nouter loop\n"
    + "".join(f"vertex {x} {y} {z}\n" for x, y, z in TRIANGLE)
    + "endloop\nendfacet\nendsolid s\n"
)
BINARY_STL = (
    bytes(80)
    + struct.pack("<I", 1)
    + struct.pack("<12fH", 0, 0, 1, *np.ravel(TRIANGLE), 0)
)


def make_case(
    folder: Path, filename: str, content: str | bytes, **config: object
) -> Path:
    """A case folder with its configuration and geometry file."""
    folder.mkdir(exist_ok=True)
    path = folder / filename
    path.write_bytes(content if isinstance(content, bytes) else content.encode())
    case = folder / "config.json"
    case.write_text(json.dumps({"geometry_file": filename, **config}))
    return case


def save_mesh(folder: Path, **content: object) -> None:
    (folder / "results").mkdir(exist_ok=True)
    savemat(folder / "results" / "generated_hull_panels.mat", content)


def test_csv_offsets(tmp_path: Path) -> None:
    case = make_case(
        tmp_path / "hull", "offsets.csv", CSV, center_of_mass_m=[0, 0, 0.5]
    )
    geometry = readVesselGeometry(case.parent)  # the folder of the case
    assert geometry["name"] == "hull" and geometry["format"] == "csv"
    assert len(geometry["sections"]) == 3 and not len(geometry["faces"])
    np.testing.assert_array_equal(
        geometry["sections"][0], [[-1, 0, 1], [-1, 0.4, 0.5], [-1, 0.5, 0]]
    )
    np.testing.assert_array_equal(geometry["center_of_mass_m"], [0, 0, 0.5])
    np.testing.assert_array_equal(geometry["section_centers_m"], [0])
    assert geometry["vessel_path"] == case.parent / "hull.mat"


def test_two_demihulls_and_a_submerged_body(tmp_path: Path) -> None:
    case = make_case(
        tmp_path / "cat",
        "offsets.csv",
        CSV,
        demihull_spacing_m=3,
        body_name="otter",
        output_filename="o.mat",
    )
    geometry = readVesselGeometry(case)
    np.testing.assert_array_equal(geometry["section_centers_m"], [-1.5, 1.5])
    assert geometry["name"] == "otter" and geometry["vessel_path"].name == "o.mat"

    body = "x_m,z_m,half_breadth_m\n" + "".join(
        f"{x},1,0\n{x},0,0.5\n{x},-1,0\n" for x in (-1, 0, 1)
    )
    case = make_case(tmp_path / "auv", "offsets.csv", body, submerged=True)
    assert len(readVesselGeometry(case)["sections"]) == 3


def test_mgf_sections_are_cut_at_the_waterline(tmp_path: Path) -> None:
    case = make_case(tmp_path / "ship", "ship.mgf", MGF, draft_m=2)
    geometry = readVesselGeometry(case)
    np.testing.assert_array_equal(
        geometry["sections"][0], [[4, 0, 2], [4, 1, 1], [4, 1, -1]]
    )
    np.testing.assert_array_equal(
        geometry["wetted_sections"][0], [[4, 0, 2], [4, 1, 1], [4, 1, 0]]
    )
    # a section listed from top to bottom is turned round
    reverse = MGF.replace("0 0\n1 1\n1 3\n", "1 3\n1 1\n0 0\n")
    case = make_case(tmp_path / "ship", "ship.mgf", reverse, draft_m=2)
    np.testing.assert_array_equal(
        readVesselGeometry(case)["sections"][0], geometry["sections"][0]
    )


def test_gdf_panels_are_mirrored(tmp_path: Path) -> None:
    geometry = readVesselGeometry(make_case(tmp_path / "g", "hull.gdf", GDF))
    vertices, faces = geometry["vertices"], geometry["faces"]
    assert vertices.shape == (16, 3) and faces.shape == (4, 4)
    np.testing.assert_array_equal(vertices[2], [2, -1, 1])  # y port, z down
    np.testing.assert_array_equal(vertices[faces].max(axis=(0, 1)), [2, 1, 1])
    np.testing.assert_array_equal(vertices[faces].min(axis=(0, 1)), [-2, -1, 0])
    np.testing.assert_array_equal(faces[1], [7, 6, 5, 4])


@pytest.mark.parametrize("content", [ASCII_STL, BINARY_STL], ids=["ascii", "binary"])
def test_stl_panels(content: str | bytes, tmp_path: Path) -> None:
    geometry = readVesselGeometry(make_case(tmp_path / "s", "hull.stl", content))
    np.testing.assert_array_equal(geometry["vertices"], TRIANGLE)
    np.testing.assert_array_equal(geometry["faces"], [[0, 1, 2]])


@pytest.mark.parametrize(
    ("form", "content", "config"),
    [
        ("csv", CSV, {}),
        ("mgf", MGF, {"draft_m": 2}),
        ("gdf", GDF, {}),
        ("stl", ASCII_STL, {}),
        ("stl", BINARY_STL, {}),
    ],
)
def test_the_format_of_a_file_without_an_extension(
    form: str, content: str | bytes, config: dict, tmp_path: Path
) -> None:
    case = make_case(tmp_path / "case", "geometry", content, **config)
    assert readVesselGeometry(case)["format"] == form


@pytest.mark.parametrize(
    ("filename", "content", "config", "message"),
    [
        ("g", "hello\n", {}, "Cannot identify"),
        ("g.csv", "x_m,z_m\n1,2\n", {}, "Missing column half_breadth_m"),
        ("g.csv", CSV + "a,b,c\n", {}, "must be finite"),
        ("g.csv", CSV.replace("0.4", "-0.4"), {}, "nonnegative"),
        ("g.csv", CSV.split("\n1,")[0], {}, "three stations"),
        ("g.csv", CSV.replace("-1,1,0\n", "-1,1,0.1\n"), {}, "from the centerline"),
        ("g.csv", CSV.replace("-1,0,0.5", "-1,0.2,0.5"), {}, "endpoint"),
        ("g.csv", CSV, {"demihull_spacing_m": 1}, "exceed the demi-hull beam"),
        ("g.csv", CSV, {"demihull_spacing_m": -1}, "positive finite"),
        ("g.gdf", GDF, {"demihull_spacing_m": 3}, "only supported for CSV"),
        ("g.csv", CSV, {"center_of_mass_m": [0, 0]}, "three finite"),
        ("g.mgf", MGF, {}, "positive draft_m"),
        ("g.mgf", MGF, {"draft_m": 2, "submerged": True}, "surface vessels only"),
        ("g.mgf", "a\nb\n", {"draft_m": 2}, "Incomplete MGF header"),
        ("g.mgf", "a\nb\nc\nd\n0\n", {"draft_m": 2}, "Invalid MGF Lpp"),
        ("g.mgf", MGF + "4 5 1\n0 0\n", {"draft_m": 2}, "station header"),
        ("g.mgf", MGF + "4 5 2.5\n", {"draft_m": 2}, "station header"),
        ("g.mgf", MGF + "4 5 3\n0 0\n", {"draft_m": 2}, "section coordinates"),
        ("g.mgf", MGF, {"draft_m": 9}, "from centerline keel to waterline"),
        ("g.mgf", MGF.split("\n2\n0\n3")[0], {"draft_m": 2}, "three wetted"),
        (
            "g.mgf",
            MGF + "4 6 4\n0 0\n1 3\n2 3\n1 1\n",
            {"draft_m": 2},
            "Disconnected",
        ),
        ("g.stl", "solid s\nendsolid s\n", {}, "No STL facets"),
        ("g.stl", ASCII_STL.replace("vertex 1 0 0\n", ""), {}, "three vertices"),
        ("g.stl", ASCII_STL.replace("1 0 0\n", "1 0\n"), {}, "three coordinates"),
        ("g.stl", ASCII_STL.replace("1 0 0\n", "nan 0 0\n"), {}, "must be finite"),
        ("g.gdf", "title\n1 9.81\n", {}, "Invalid GDF header"),
        ("g.gdf", GDF.replace("1 1\n1\n", "1 1\n2\n"), {}, "panel count"),
    ],
)
def test_bad_geometry(
    filename: str, content: str, config: dict, message: str, tmp_path: Path
) -> None:
    case = make_case(tmp_path / "case", filename, content, **config)
    with pytest.raises(ValueError, match=message):
        readVesselGeometry(case)


def test_bad_cases(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="No case configuration"):
        readVesselGeometry(tmp_path)
    case = tmp_path / "config.json"
    case.write_text("[1]")
    with pytest.raises(ValueError, match="JSON object"):
        readVesselGeometry(case)
    case.write_text("{}")
    with pytest.raises(ValueError, match="Expected geometry_file"):
        readVesselGeometry(case)
    case.write_text(json.dumps({"offset_points_csv": "none.csv"}))
    with pytest.raises(FileNotFoundError, match=r"none\.csv"):
        readVesselGeometry(case)


def test_the_saved_mesh(tmp_path: Path) -> None:
    case = make_case(tmp_path / "hull", "offsets.csv", CSV)
    geometry = readVesselGeometry(case)
    assert not readCapytaineMesh(geometry)["available"]

    faces = [[1, 2, 3, 3]]
    save_mesh(case.parent, vertices=TRIANGLE, faces=faces, coordinate_system="MSS_FSD")
    mesh = readCapytaineMesh(geometry)
    assert mesh["available"] and mesh["center_of_mass_m"] is None
    np.testing.assert_array_equal(mesh["vertices"], TRIANGLE)
    np.testing.assert_array_equal(mesh["faces"], [[0, 1, 2, 2]])

    # an older export has x aft and z up; the CG is that of the solved vessel
    save_mesh(case.parent, vertices=TRIANGLE, faces=faces)
    savemat(case.parent / "hull.mat", {"vessel": {"main": {"CG": [1, 0, 2]}}})
    mesh = readCapytaineMesh(geometry)
    np.testing.assert_array_equal(mesh["vertices"][2], [0, 1, -0.5])
    np.testing.assert_array_equal(mesh["center_of_mass_m"], [1, 0, 2])


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ({"faces": [[1, 2, 3]]}, "vertices and faces"),
        ({"vertices": [[1, 2]], "faces": [[1, 2, 3]]}, "N-by-3"),
        ({"vertices": TRIANGLE, "faces": [[1, 2, 4]]}, "valid triangle"),
        (
            {"vertices": TRIANGLE, "faces": [[1, 2, 3]], "coordinate_system": "z_up"},
            "MSS_FSD",
        ),
    ],
)
def test_bad_meshes(content: dict, message: str, tmp_path: Path) -> None:
    case = make_case(tmp_path / "hull", "offsets.csv", CSV)
    save_mesh(case.parent, **content)
    with pytest.raises(ValueError, match=message):
        readCapytaineMesh(readVesselGeometry(case))


@pytest.mark.parametrize(
    ("filename", "content", "config", "subtitle"),
    [
        ("o.csv", CSV, {}, "CSV offset sections"),
        ("o.csv", CSV, {"demihull_spacing_m": 3}, "demi-hull sections"),
        ("s.mgf", MGF, {"draft_m": 2}, "blue wetted"),
        ("h.gdf", GDF, {"center_of_mass_m": [0, 0, 0.5]}, "GDF source panels"),
    ],
)
def test_the_figure(
    filename: str, content: str, config: dict, subtitle: str, tmp_path: Path
) -> None:
    pytest.importorskip("matplotlib")
    case = make_case(tmp_path / "hull", filename, content, **config)
    figure = plotVesselGeometry(case, display=False)[1]
    above, below = figure.axes
    assert subtitle in above.get_title()
    assert above.get_zlim()[0] > above.get_zlim()[1]  # z is down
    assert "No saved mesh yet" in below.texts[0].get_text()

    save_mesh(case.parent, vertices=TRIANGLE, faces=[[1, 2, 3]])
    basename = tmp_path / "picture"
    above, below = plotVesselGeometry(case, basename=basename, display=False)[1].axes
    assert "1 panels (MSS FSD)" in below.get_title()
    assert above.get_xlim() == below.get_xlim()
    assert above.get_zlim() == below.get_zlim()
    if hasattr(below, "shareview"):  # the views stay linked
        below.set_xlim(-7, 7)
        assert above.get_xlim() == (-7, 7)
    assert (tmp_path / "picture_fig1.png").is_file()
