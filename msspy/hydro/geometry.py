"""The hull of an MSS-Capytaine case: its source geometry and its solver mesh.

Ported from ``matlab/plotVesselGeometry.m`` of MSS-Capytaine and the readers that
it calls (MIT license, copyright 2026 Thor I. Fossen), at commit 80e1eaa of
https://github.com/cybergalactic/MSS-Capytaine. The cases themselves are not part
of this package: give the path of a case of your own copy.

Coordinates are those of MSS: x forward, y starboard, z down. Faces hold indices
into the vertices, starting at 0.
"""

import itertools
import json
import re
from collections.abc import Mapping
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from scipy.io import loadmat

from ..library.plotting import BLACK, RED, Figure, figures

Array = NDArray[np.float64]

_PANEL = {
    "facecolor": (0.65, 0.78, 0.9),
    "edgecolor": (0.2, 0.3, 0.4),
    "linewidth": 0.25,
}
_WETTED, _DRY = (0.05, 0.35, 0.7), (0.75, 0.75, 0.75)
_CSV_COLUMNS = ("x_m", "z_m", "half_breadth_m")


def _text(path: Path) -> str:
    return path.read_text(encoding="utf-8-sig", errors="replace")


def _numbers(text: str) -> list[float]:
    """The numbers that ``text`` starts with, as ``sscanf`` reads them."""
    values = []
    for word in text.split():
        try:
            values.append(float(word))
        except ValueError:
            break
    return values


def _is_count(value: float) -> bool:
    return np.isfinite(value) and value > 0 and value == int(value)


def _is_binary_stl(content: bytes) -> bool:
    if len(content) < 84:
        return False
    count = int.from_bytes(content[80:84], "little")
    return count > 0 and len(content) == 84 + 50 * count


def _detect_format(path: Path) -> str:
    """csv, mgf, gdf or stl, from the extension or else from the contents."""
    extension = path.suffix.lower()
    if extension in (".csv", ".mgf", ".gdf", ".stl"):
        return extension[1:]
    content = path.read_bytes()
    if _is_binary_stl(content):
        return "stl"
    prefix = content[:4096].decode("utf-8-sig", errors="replace")
    lines = prefix.splitlines() or [""]
    if set(_CSV_COLUMNS) <= {name.strip() for name in lines[0].split(",")}:
        return "csv"
    if all(
        re.search(pattern, prefix, re.IGNORECASE)
        for pattern in (r"facet\s+normal", r"vertex\s+", "endfacet")
    ):
        return "stl"
    if len(lines) >= 4:
        scales, flags, count = (_numbers(line) for line in lines[1:4])
        if (
            len(scales) >= 2
            and min(scales[:2]) > 0
            and len(flags) >= 2
            and set(flags[:2]) <= {0, 1}
            and len(count) == 1
            and _is_count(count[0])
        ):
            return "gdf"
    if len(lines) >= 9:
        lpp, identifier, x, count, point = (_numbers(line) for line in lines[4:9])
        if (
            [len(lpp), len(identifier), len(x), len(count), len(point)]
            == [1, 1, 1, 1, 2]
            and lpp[0] > 0
            and (identifier[0] == 0 or _is_count(identifier[0]))
            and count[0] >= 2
            and _is_count(count[0])
        ):
            return "mgf"
    raise ValueError("Cannot identify geometry contents; use CSV, MGF, GDF or STL.")


def _csv_sections(path: Path, submerged: bool) -> list[Array]:
    """The offset sections of a CSV file, one ``(n, 3)`` array for each x."""
    lines = _text(path).splitlines()
    header = [name.strip() for name in lines[0].split(",")] if lines else []
    for name in _CSV_COLUMNS:
        if header.count(name) != 1:
            raise ValueError(f"Missing column {name}")
    rows = [line.split(",") for line in lines[1:] if line.strip()]
    try:
        values = np.array(rows, dtype=float)
    except ValueError:
        values = np.empty(0)
    if (
        values.ndim != 2
        or values.shape[1] != len(header)
        or not np.all(np.isfinite(values))
    ):
        raise ValueError("CSV coordinates must be finite.")
    x, z, y = (values[:, header.index(name)] for name in _CSV_COLUMNS)
    if np.any(y < 0):
        raise ValueError("Half breadth must be nonnegative.")
    stations = np.unique(x)
    if stations.size < 3:
        raise ValueError("At least three stations are required.")
    sections = []
    for station in stations:
        p = np.column_stack((x, y, z))[x == station]
        if len(p) < 2 or np.any(np.diff(p[:, 2]) > 1e-9) or abs(p[0, 1]) > 1e-9:
            raise ValueError(
                "Sections must run from the centerline bottom to top "
                "(decreasing FSD z)."
            )
        if (not submerged and (np.any(p[:, 2] < -1e-9) or abs(p[-1, 2]) > 1e-9)) or (
            submerged and abs(p[-1, 1]) > 1e-9
        ):
            raise ValueError("Invalid section endpoint or FSD vertical coordinates.")
        sections.append(p)
    return sections


def _clip_profile(profile: Array, draft: float) -> Array:
    """The part of an MGF section below the waterline, ``(y, height)`` rows."""
    wet: list = []
    for p, q in itertools.pairwise(profile):
        p_in, q_in = p[1] <= draft, q[1] <= draft
        if not p_in and not q_in:
            continue
        if p_in != q_in:
            crossing = p + (q - p) * (draft - p[1]) / (q[1] - p[1])
            crossing[1] = draft
            if p_in:
                q = crossing
            else:
                p = crossing
        if wet and np.max(np.abs(wet[-1] - p)) > 1e-8:
            raise ValueError("Disconnected wetted section contour.")
        if not wet:
            wet.append(p.copy())
        if np.max(np.abs(wet[-1] - q)) > 1e-10:
            wet.append(q.copy())
    if len(wet) < 2 or np.ptp([point[1] for point in wet]) <= 1e-10:
        return np.empty((0, 2))
    contour = np.array(wet)
    if abs(contour[0, 0]) > 1e-6 or abs(contour[-1, 1] - draft) > 1e-6:
        raise ValueError("Wetted contour must run from centerline keel to waterline.")
    contour[0, 0], contour[-1, 1] = 0, draft
    return contour


def _mgf_sections(path: Path, draft: float) -> tuple[list[Array], list[Array]]:
    """All the sections of an MGF file, and their parts below the waterline."""
    lines = _text(path).splitlines()
    if len(lines) < 4:
        raise ValueError("Incomplete MGF header.")
    words = iter(" ".join(lines[4:]).split())

    def read() -> float | None:
        try:
            return float(next(words))
        except (StopIteration, ValueError):
            return None

    lpp = read()
    if lpp is None or not np.isfinite(lpp) or lpp <= 0:
        raise ValueError("Invalid MGF Lpp.")

    def body(station: float, points: Array) -> Array:
        x = np.full(len(points), -station)
        return np.column_stack((x, points[:, 0], draft - points[:, 1]))

    sections, wetted = [], []
    while read() is not None:  # the identifier of a station
        x, count = read(), read()
        if x is None or count is None or not np.isfinite(x) or not count >= 2:
            raise ValueError("Invalid station header.")
        if not _is_count(count):
            raise ValueError("Invalid station header.")
        values = [read() for _ in range(2 * int(count))]
        profile = np.array(values, dtype=float).reshape(-1, 2)  # None is NaN
        if not np.all(np.isfinite(profile)) or np.any(profile[:, 0] < 0):
            raise ValueError("Invalid section coordinates.")
        if profile[0, 1] > profile[-1, 1]:
            profile = profile[::-1]
        sections.append(body(x, profile))
        wet = _clip_profile(profile, draft)
        if len(wet):
            wetted.append(body(x, wet))
    if len(wetted) < 3:
        raise ValueError("MGF needs at least three wetted stations.")
    return sections, wetted


def _stl_panels(path: Path) -> tuple[Array, NDArray]:
    content = path.read_bytes()
    if _is_binary_stl(content):
        facet = np.dtype([("values", "<f4", 12), ("attribute", "<u2")])
        values = np.frombuffer(content, facet, offset=84)["values"]
        vertices = values[:, 3:].reshape(-1, 3).astype(float)  # after the normal
    else:
        text = content.decode("utf-8", errors="replace")
        facets = re.findall(
            r"facet\s+normal([\s\S]*?)endfacet", text, flags=re.IGNORECASE
        )
        if not facets:
            raise ValueError("No STL facets found.")
        points = []
        for facet in facets:
            found = re.findall(r"vertex\s+([^\r\n]+)", facet, flags=re.IGNORECASE)
            if len(found) != 3:
                raise ValueError("Each facet needs three vertices.")
            for point in found:
                values = _numbers(point)
                if len(values) != 3:
                    raise ValueError("Each vertex needs three coordinates.")
                points.append(values)
        vertices = np.array(points)
    if not np.all(np.isfinite(vertices)):
        raise ValueError("STL coordinates must be finite.")
    return vertices, np.arange(len(vertices)).reshape(-1, 3)


def _gdf_panels(path: Path) -> tuple[Array, NDArray]:
    """The panels of a WAMIT GDF file, mirrored as its symmetry flags say."""
    lines = _text(path).splitlines()
    header = [_numbers(line) for line in lines[1:4]]
    scales, flags, count = header if len(header) == 3 else ([], [], [])
    if (
        len(scales) < 2
        or min(scales[:2]) <= 0
        or len(flags) < 2
        or not set(flags[:2]) <= {0, 1}
        or not count
        or not _is_count(count[0])
    ):
        raise ValueError("Invalid GDF header.")
    count = int(count[0])
    values = np.array(_numbers(" ".join(lines[4:])))
    if values.size != 12 * count or not np.all(np.isfinite(values)):
        raise ValueError("GDF panel count does not match its coordinates.")
    vertices = values.reshape(-1, 3) * [1, -1, -1]
    faces = np.arange(4 * count).reshape(-1, 4)
    for axis, symmetric in enumerate(flags[:2]):
        if symmetric:
            mirrored = vertices.copy()
            mirrored[:, axis] *= -1
            faces = np.vstack((faces, faces[:, ::-1] + len(vertices)))
            vertices = np.vstack((vertices, mirrored))
    return vertices, faces


def _three(value: object) -> Array | None:
    """``value`` as three finite numbers, or ``None``."""
    try:
        array = np.asarray(value, dtype=float).ravel()
    except (TypeError, ValueError):
        return None
    return array if array.size == 3 and np.all(np.isfinite(array)) else None


def _positive(value: object) -> bool:
    return (
        isinstance(value, int | float)
        and not isinstance(value, bool)
        and bool(np.isfinite(value))
        and value > 0
    )


def readVesselGeometry(case: str | Path) -> dict:
    """Read the source hull of a case: its ``config.json``, or its folder.

    The fields are those of MATLAB: ``name``, ``format`` (csv, mgf, gdf or stl),
    ``path``, ``config_path``, ``results_dir``, ``vessel_path``, ``vertices`` and
    ``faces`` of a panel file, or ``sections`` and ``wetted_sections`` of offsets,
    ``center_of_mass_m`` (``None`` if not given) and ``section_centers_m``.

    MATLAB documentation
    --------------------
    From ``matlab/private/readVesselGeometry.m`` of MSS-Capytaine:

    Read source CSV/MGF/GDF/STL without a solve. Returned coordinates are MSS FSD.
    Accept a catalogue folder, a unique body_name, or a JSON file path.
    """
    config_path = Path(case)
    if config_path.is_dir():
        config_path = config_path / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"No case configuration: {config_path}")
    config = json.loads(_text(config_path))
    if not isinstance(config, dict):
        raise ValueError("The MSS-Capytaine configuration must be a JSON object.")
    case_dir = config_path.parent
    name = str(config.get("body_name", case_dir.resolve().name))
    filename = config.get("geometry_file", config.get("offset_points_csv"))
    if not filename:
        raise ValueError("Expected geometry_file in config.json.")
    path = case_dir / str(filename)
    if not path.is_file():
        raise FileNotFoundError(f"Geometry file not found: {path}")

    form = _detect_format(path)
    geometry = {
        "name": name,
        "format": form,
        "path": path,
        "config_path": config_path,
        "results_dir": case_dir / str(config.get("output_dir", "results")),
        "vessel_path": case_dir / str(config.get("output_filename", f"{name}.mat")),
        "vertices": np.empty((0, 3)),
        "faces": np.empty((0, 3), dtype=int),
        "sections": [],
        "wetted_sections": [],
        "center_of_mass_m": None,
        "section_centers_m": np.zeros(1),
    }
    spacing = config.get("demihull_spacing_m")
    if spacing is not None:
        if form != "csv":
            raise ValueError(
                "demihull_spacing_m is only supported for CSV demi-hull offsets."
            )
        if not _positive(spacing):
            raise ValueError(
                "demihull_spacing_m must be a positive finite centerline distance."
            )
        geometry["section_centers_m"] = np.array([-spacing / 2, spacing / 2])
    if "center_of_mass_m" in config:
        geometry["center_of_mass_m"] = _three(config["center_of_mass_m"])
        if geometry["center_of_mass_m"] is None:
            raise ValueError(
                "center_of_mass_m must contain three finite FSD coordinates."
            )

    submerged = bool(config.get("submerged", False))
    if form == "csv":
        sections = _csv_sections(path, submerged)
        if spacing is not None and spacing <= 2 * max(p[:, 1].max() for p in sections):
            raise ValueError(
                "demihull_spacing_m must exceed the demi-hull beam; hulls must not "
                "touch or overlap."
            )
        geometry["sections"] = geometry["wetted_sections"] = sections
    elif form == "mgf":
        draft = config.get("draft_m")
        if not _positive(draft):
            raise ValueError("MGF geometry requires positive draft_m.")
        if submerged:
            raise ValueError("MGF import currently supports surface vessels only.")
        geometry["sections"], geometry["wetted_sections"] = _mgf_sections(path, draft)
    else:
        read = _stl_panels if form == "stl" else _gdf_panels
        geometry["vertices"], geometry["faces"] = read(path)
    return geometry


def readCapytaineMesh(geometry: Mapping) -> dict:
    """The hull panels that the solver saved for the case of ``geometry``.

    Return ``available``, ``path``, ``vertices``, ``faces`` and
    ``center_of_mass_m`` of the solved vessel. A case that has not been solved
    has no mesh: ``available`` is then ``False``.

    MATLAB documentation
    --------------------
    From ``matlab/private/readCapytaineMesh.m`` of MSS-Capytaine:

    Read saved solver hull panels in FSD; a missing solve is a normal preview.
    """
    path = Path(geometry["results_dir"]) / "generated_hull_panels.mat"
    mesh = {
        "available": False,
        "path": path,
        "vertices": np.empty((0, 3)),
        "faces": np.empty((0, 3), dtype=int),
        "center_of_mass_m": None,
    }
    if not path.is_file():
        return mesh
    data = loadmat(path)
    if "vertices" not in data or "faces" not in data:
        raise ValueError("The saved mesh must contain vertices and faces.")
    vertices, faces = np.asarray(data["vertices"]), np.asarray(data["faces"])
    if (
        vertices.dtype.kind not in "fiu"
        or vertices.ndim != 2
        or vertices.shape[1] != 3
        or not vertices.size
        or not np.all(np.isfinite(vertices))
    ):
        raise ValueError("Hull-panel vertices must be a finite numeric N-by-3 array.")
    if (
        faces.dtype.kind not in "fiu"
        or faces.ndim != 2
        or faces.shape[1] not in (3, 4)
        or not faces.size
        or not np.all(np.isfinite(faces))
        or np.any(faces != np.round(faces))
        or faces.min() < 1
        or faces.max() > len(vertices)
    ):
        raise ValueError("Hull panels must hold valid triangle or quadrilateral faces.")
    vertices = vertices.astype(float)
    if "coordinate_system" not in data:
        # older exports stored x aft, y starboard, z up
        vertices = vertices * [-1, 1, -1]
    elif "".join(np.ravel(data["coordinate_system"])) != "MSS_FSD":
        raise ValueError("Expected MSS_FSD panel coordinates.")
    mesh.update(available=True, vertices=vertices, faces=faces.astype(int) - 1)
    # the solved CG, rather than one of a configuration edited since
    vessel_path = Path(geometry["vessel_path"])
    if vessel_path.is_file():
        vessel = loadmat(vessel_path, simplify_cells=True).get("vessel")
        main = vessel.get("main") if isinstance(vessel, dict) else None
        if isinstance(main, dict) and "CG" in main:
            mesh["center_of_mass_m"] = _three(main["CG"])
    return mesh


def _lines(sections: list, centers: Array) -> list[Array]:
    """Both sides of the sections of each hull."""
    lines = []
    for center in centers:
        for points in sections:
            for side in (1, -1):
                line = points.copy()
                line[:, 1] = center + side * points[:, 1]
                lines.append(line)
    return lines


def plotVesselGeometry(
    case: str | Path, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Plot the source hull of a case above the mesh that the solver saved.

    ``case`` is the ``config.json`` of an MSS-Capytaine case, or its folder. The
    figure works before the case is solved, with a note in place of the mesh.
    Turning or zooming one of the two views does the same to the other
    (Matplotlib 3.8 or later).

    MATLAB documentation
    --------------------
    From ``matlab/plotVesselGeometry.m`` of MSS-Capytaine:

    plotVesselGeometry compares source geometry and saved Capytaine hull panels.
    Top: CSV/MGF sections or GDF/STL source panels. Bottom: saved solver mesh.
    Before solving, the bottom subplot explains that no saved mesh is available.
    Both use MSS FSD; no Python process or MSS installation is needed to plot.
    Examples:
      plotVesselGeometry('testShip')
      plotVesselGeometry('otter_80kg')
      plotVesselGeometry('supply')
      plotVesselGeometry('tanker')
      plotVesselGeometry('wigley')
    A JSON file path is also accepted. If the geometry filename has no known
    extension, the reader identifies its format from the file contents.
    MGF uses draft_m from JSON. STL must already be in metres and MSS FSD.
    CSV demihull_spacing_m places two identical hulls at y = +/-spacing/2.
    The mesh is read from output_dir/generated_hull_panels.mat (default results/).
    Plotting never generates panels or reruns the solver. Rerun Python after
    changing geometry or meshing settings to refresh the saved mesh.
    """
    geometry = readVesselGeometry(case)
    mesh = readCapytaineMesh(geometry)
    centers = geometry["section_centers_m"]
    if len(geometry["faces"]):
        curves = []
        points = [geometry["vertices"]]
        subtitle = f"{geometry['format'].upper()} source panels"
    elif geometry["format"] == "mgf":
        curves = [
            (_lines(geometry["sections"], centers), _DRY, 0.5),
            (_lines(geometry["wetted_sections"], centers), _WETTED, 1.0),
        ]
        points = [line for lines, _, _ in curves for line in lines]
        subtitle = "MGF sections: blue wetted, grey above water"
    else:
        curves = [(_lines(geometry["sections"], centers), _WETTED, 0.8)]
        points = list(curves[0][0])
        subtitle = "CSV offset sections"
        if len(centers) == 2:
            subtitle = "CSV demi-hull sections, placed at configured spacing"
    for cg in (geometry["center_of_mass_m"], mesh["center_of_mass_m"]):
        if cg is not None:
            points.append(cg[None])
    if mesh["available"]:
        points.append(mesh["vertices"])
    # the same limits and scale in both views
    everything = np.vstack(points)
    low, high = everything.min(axis=0), everything.max(axis=0)
    margin = 0.02 * max(high - low)
    low, high = low - margin, high + margin

    with figures(basename, display) as new:
        from matplotlib.ticker import MaxNLocator
        from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection

        figure = new(1, f"{geometry['name']} geometry", (9, 9))

        def view(row: int, title: str) -> object:
            axes = figure.add_subplot(2, 1, row, projection="3d")
            axes.set(
                xlabel="x forward [m]",
                ylabel="y starboard [m]",
                zlabel="z down [m]",
                title=title,
                xlim=(low[0], high[0]),
                ylim=(low[1], high[1]),
                zlim=(high[2], low[2]),  # z is down
            )
            axes.view_init(elev=30, azim=-127.5)  # MATLAB view(3)
            span = np.maximum(high - low, 0.15 * max(high - low))
            axes.set_box_aspect(span, zoom=1.1)
            # keep the numbers of the short sides apart, and the labels off them
            for axis, size in zip(
                (axes.xaxis, axes.yaxis, axes.zaxis), span, strict=True
            ):
                long = size > 0.5 * max(span)
                prune = "upper" if axis is axes.zaxis else None
                axis.set_major_locator(MaxNLocator(6 if long else 2, prune=prune))
                axis.labelpad = 22 if long and axis is axes.xaxis else 8
            return axes

        def panels(axes: object, vertices: Array, faces: NDArray) -> None:
            axes.add_collection3d(Poly3DCollection(vertices[faces], **_PANEL))

        def center_of_gravity(axes: object, cg: Array | None) -> None:
            if cg is not None:
                axes.plot(*cg[:, None], "x", color=RED, markersize=9, zorder=10)
                axes.text(*cg, " CG", color=RED, zorder=10)

        axes = view(1, f"{geometry['name']} source geometry\n{subtitle}")
        if curves:
            for lines, color, width in curves:
                axes.add_collection3d(
                    Line3DCollection(lines, colors=color, linewidths=width)
                )
        else:
            panels(axes, geometry["vertices"], geometry["faces"])
        center_of_gravity(axes, geometry["center_of_mass_m"])

        if mesh["available"]:
            count = len(mesh["faces"])
            below = view(2, f"Saved Capytaine hull mesh\n{count} panels (MSS FSD)")
            panels(below, mesh["vertices"], mesh["faces"])
            center_of_gravity(below, mesh["center_of_mass_m"])
            # turning or zooming one view does the same to the other
            for share in ("shareview", "sharex", "sharey", "sharez"):
                if hasattr(below, share):  # Matplotlib 3.8
                    getattr(below, share)(axes)
        else:
            below = figure.add_subplot(2, 1, 2)
            below.axis("off")
            below.set_title("Capytaine hull mesh")
            below.text(
                0.5,
                0.5,
                "No saved mesh yet.\nRun Python for this case, then plot again.",
                color=BLACK,
                horizontalalignment="center",
                transform=below.transAxes,
            )
    return new.figures
