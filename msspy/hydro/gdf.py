"""WAMIT geometry files, ported from MSS ``HYDRO/utils/gdf``.

A low-order GDF file holds panels of four vertices, as an array of shape
(panels, 12) here. ``gdf2body``, ``gdf_edit`` and ``gdf_waterline`` write a new
file and return its panels; ``plotGdf2body``, ``plotGdf_edit`` and
``plotGdf_waterline`` draw them. File names can be given without their suffix,
as in MATLAB. The other plot functions take the arguments of MATLAB, then
``basename`` and ``display``. Indices start at 0.

Matplotlib is only imported when a figure is drawn.
"""

from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..library.constants import mssConstants
from ..library.plotting import (
    BLACK,
    BLUE,
    GRAY,
    RED,
    Axes,
    Figure,
    Figures,
    _matplotlib,
    figures,
    panel,
)

Array = NDArray[np.float64]

_PALE_BLUE = (0.3, 0.5, 0.9)


def _file(name: str | Path, suffix: str) -> Path:
    """The path of ``name``, with ``suffix`` added unless it is there."""
    text = str(name)
    return Path(text if text.lower().endswith(suffix) else text + suffix)


def _stem(name: str | Path) -> str:
    text = str(name)
    return text[:-4] if text.lower().endswith(".gdf") else text


def _leading_numbers(line: str) -> list[float]:
    """The numbers at the start of a header line, before any words."""
    numbers = []
    for word in line.replace(",", " ").split():
        try:
            numbers.append(float(word))
        except ValueError:
            break
    return numbers


def _vertices(lines: Sequence[str], source: Path) -> Array:
    try:
        return np.array(" ".join(lines).replace(",", " ").split(), dtype=float)
    except ValueError as error:
        raise ValueError(f"{source}: the panel data must be numbers") from error


def read_gdf(filename: str | Path) -> dict:
    """Read a low-order GDF file, with 12 or 3 numbers on each line.

    Return ``header`` (the four first lines), ``ULEN``, ``GRAV``, ``ISX``,
    ``ISY`` and ``panels`` of shape (panels, 12). Higher-order files, which
    describe the hull with patches, are not supported.
    """
    path = _file(filename, ".gdf")
    lines = path.read_text(encoding="latin-1").splitlines()
    header = lines[:4]
    numbers = [_leading_numbers(line) for line in header[1:]]
    values = _vertices(lines[4:], path) if len(lines) > 4 else np.zeros(0)
    if (
        len(header) < 4
        or any(len(n) < count for n, count in zip(numbers, (2, 2, 1), strict=True))
        or "IGDEF" in header[3]
        or values.size != 12 * numbers[2][0]
    ):
        raise ValueError(f"{path} is not a low-order GDF file")
    (ULEN, GRAV), (ISX, ISY) = numbers[0][:2], numbers[1][:2]
    return {
        "header": header,
        "ULEN": ULEN,
        "GRAV": GRAV,
        "ISX": int(ISX),
        "ISY": int(ISY),
        "panels": values.reshape(-1, 12),
    }


def _write_gdf(
    path: Path, header: Sequence[str], panels: Array, line_format: str, per_line: int
) -> None:
    with path.open("w", encoding="latin-1", newline="\n") as file:
        file.write("".join(f"{line}\n" for line in header))
        for row in panels.reshape(-1, per_line):
            file.write(line_format % tuple(row) + "\n")


def gdf2body(
    vessel_name: str | Path,
    code: str,
    g: float | None = None,
    CG: ArrayLike = (0.0, 0.0, 0.0),
    Lpp: float | None = None,
) -> dict:
    """Move a GDF file to the CG and set its gravity, into ``<name>CG.gdf``.

    ``code`` is ``"veres"`` (4 header lines, 12 numbers per line) or
    ``"seaway"`` (7 header lines, 3 numbers per line). Where MATLAB prompts,
    give ``g``, ``CG`` with respect to [Lpp/2, 0, WL] and, for ``"seaway"``,
    ``Lpp``. Return ``filename``, ``panels``, ``ISY``, ``CG`` and ``g``.

    MATLAB documentation
    --------------------
    From ``HYDRO/utils/gdf/gdf2body.m``:

    GDF2BODY (MSS HYDRO)

    gdf2body(vessel_name,code) transforms the GDF file from h-frame origin to the
    b-frame origin. It is also possible to modify the acceleration of gravity in
    the GDF file. All data in WAMIT are computed in the b-frame.

    Example:

    >> gdf2body('supply','seaway') updates the GDF file supply.gdf and stores
                                   the results in supplyCG.gdf

    Function input: vessel_name    string describing the GDF-file
                    code           string: 'veres' or 'seaway'

    -------------------------------------------------------------------------

    User inputs:    g         Acceleration of gravity (m/s^2)
                    xg,yg,zg  Body-fixed CG with respect to the global coordinate
                              system (Lpp/2,0,WL). Axes: forward, port, upwards

    Output:         vesselCG  updated GDF file with new CG and g
    -------------------------------------------------------------------------
    Original author: Thor I. Fossen
    Date:      2005-09-17

    Revisions: 2005-10-20 (TIF): extended to read octopus seaway files
    ________________________________________________________________

    MSS HYDRO is a Matlab toolbox for guidance, navigation and control.
    The toolbox is part of the Marine Systems Simulator (MSS).
    """
    if code not in ("veres", "seaway"):
        raise ValueError("code must be 'veres' or 'seaway'")
    g = mssConstants().g if g is None else float(g)
    CG = np.ravel(CG).astype(float)
    if CG.size != 3:
        raise ValueError("CG must have 3 coordinates")
    if code == "seaway" and Lpp is None:
        raise ValueError("Lpp is needed for a seaway file")

    name = _stem(vessel_name)
    path = _file(vessel_name, ".gdf")
    lines = path.read_text(encoding="latin-1").splitlines()
    count, gravity = (4, 1) if code == "veres" else (7, 4)
    header = lines[:count]
    ulen = _leading_numbers(header[gravity])[0]
    header[gravity] = f" {ulen:.10g}  {g:.10g}"
    panels = int(_leading_numbers(header[count - 1])[0])
    values = _vertices(lines[count:], path)
    if values.size < 12 * panels:
        raise ValueError(f"{path} has fewer than {panels} panels")
    vertices = values[: 12 * panels].reshape(-1, 3)
    if code == "seaway":
        # As upstream: the distance from the file origin to Lpp/2 is Lpp/2 - min(x)
        vertices = vertices - [Lpp / 2 - vertices[:, 0].min(), 0, 0]
    vertices = vertices - CG
    new = vertices.reshape(-1, 12)

    target = Path(f"{name}CG.gdf")
    if code == "veres":
        _write_gdf(target, header, new, " %f" * 12 + " ", 12)
    else:
        _write_gdf(target, header, new, " %f %f %f  ", 3)
    symmetry = _leading_numbers(header[2 if code == "veres" else 5])
    ISY = int(symmetry[1]) if len(symmetry) > 1 else 0
    return {"filename": target, "panels": new, "ISY": ISY, "CG": CG, "g": g}


def gdf_edit(filename: str | Path, eps_z: float = 0.05, eps_dist: float = 0.1) -> dict:
    """Close the waterline curve of a GDF file, into ``<name>new.gdf``.

    Vertices closer than ``eps_dist`` to a point within ``eps_z`` of the
    waterline are moved to that point. Return ``filename``, ``original`` and
    ``panels``, and ``ISY``.

    MATLAB documentation
    --------------------
    From ``HYDRO/utils/gdf/gdf_edit.m``:

    GDF_EDIT  script for generation of a new Wamit GDF file fixing the problem
    that the waterline is not a closed curve (edit the file manually)

    Original authors: Thor I. Fossen and �yvind Smogeli
    _________________________________________________________________________

    MSS HYDRO is a Matlab toolbox for guidance, navigation and control.
    The toolbox is part of the Marine Systems Simulator (MSS).
    """
    data = read_gdf(filename)
    points = data["panels"].reshape(-1, 3).copy()
    for m in range(len(points)):
        if abs(points[m, 2]) < eps_z:
            points[np.linalg.norm(points - points[m], axis=1) < eps_dist] = points[m]
    new = points.reshape(-1, 12)

    target = Path(f"{_stem(filename)}new.gdf")
    header = [" MC generated Wamit GDF file using ShipX data", *data["header"][1:]]
    _write_gdf(target, header, new, " %.8g" * 12, 12)
    return {
        "filename": target,
        "original": data["panels"],
        "panels": new,
        "ISY": data["ISY"],
    }


def _clip_panel(quad: Array) -> list[Array]:
    """The part of a panel (4, 3) with z <= 0, as one or two panels."""
    _, first = np.unique(quad, axis=0, return_index=True)
    vertices = quad[np.sort(first)]  # a triangle repeats a vertex
    polygon = []
    a = vertices[-1]
    for b in vertices:
        if a[2] * b[2] < 0:  # only strict crossings, so no vertex comes twice
            xy = (a[2] * b[:2] - b[2] * a[:2]) / (a[2] - b[2])
            polygon.append(np.array([*xy, 0.0]))
        if b[2] <= 0:
            polygon.append(b)
        a = b
    if len(polygon) in (3, 4):
        return [np.array([*polygon, polygon[-1]][:4])]
    if len(polygon) == 5:  # split along an internal diagonal
        return [
            np.array(polygon[:4]),
            np.array([polygon[0], polygon[3], polygon[4], polygon[4]]),
        ]
    raise ValueError("Expected a convex triangular or quadrilateral panel")


def gdf_waterline(filename: str | Path, draft: float = 7.0) -> dict:
    """Clip the panels at the draft ``draft`` (m), into ``<name>new.gdf``.

    The z axis is moved so that the waterline, ``draft`` above the lowest
    vertex, is z = 0. Panels above it are removed, and those across it are
    clipped: one with five corners is split in two. The panels must be convex
    and numbered counterclockwise as seen from the fluid, which is not checked.
    Return ``filename``, ``original`` (the panels read), ``panels``, ``ISX``,
    ``ISY`` and ``draft``.

    MATLAB documentation
    --------------------
    From ``HYDRO/utils/gdf/gdf_waterline.m``:

    GDF_WATERLINE Clip low-order WAMIT panels at a specified draft (m).
      gdf_waterline uses the MSS tanker at 7 m draft and writes tankernew.gdf
      in the current folder. An existing local tanker.gdf takes precedence.
      panels = gdf_waterline('ship.gdf',5,false) writes shipnew.gdf without
      plotting. Each output row contains four consecutive (x,y,z) vertices.
      The baseline is the lowest vertex. Input panels must be convex and
      ordered counterclockwise as viewed from the fluid.

    Original author: Thor I. Fossen
    2026-12-31: Read and clip panels without external geometry functions.
    """
    if not (np.ndim(draft) == 0 and np.isfinite(draft) and draft > 0):
        raise ValueError("draft must be a finite positive number")
    data = read_gdf(filename)
    shifted = data["panels"].reshape(-1, 4, 3).copy()
    shifted[:, :, 2] -= shifted[:, :, 2].min() + draft

    new = []
    for quad in shifted:
        z = quad[:, 2]
        if np.all(z >= 0):
            continue
        new += [quad] if np.all(z <= 0) else _clip_panel(quad)
    panels = np.array(new).reshape(-1, 12)

    target = Path(f"{_stem(filename)}new.gdf")
    header = [
        f"Modified GDF file with draft: {draft:g} m",
        data["header"][1],
        data["header"][2],
        f"{len(panels)}",
    ]
    _write_gdf(target, header, panels, " %.17g" * 12, 12)
    return {
        "filename": target,
        "original": data["panels"],
        "panels": panels,
        "ISX": data["ISX"],
        "ISY": data["ISY"],
        "draft": draft,
    }


def _quads(panels: ArrayLike, mirror: bool) -> Array:
    """The panels as (n, 4, 3), with their mirror images in y if ``mirror``."""
    quads = np.asarray(panels, dtype=float).reshape(-1, 4, 3)
    if mirror:
        quads = np.concatenate((quads, quads * [1, -1, 1]))
    return quads


def _equal_axes(axes: Axes, points: Array) -> None:
    """``axis('equal')`` for a 3-D plot of ``points`` (n, 3)."""
    low, high = points.min(axis=0), points.max(axis=0)
    span = np.maximum(high - low, 0.05 * np.max(high - low) + 1e-9)
    from matplotlib.ticker import MaxNLocator

    middle = (low + high) / 2

    for limits, axis, centre, length in zip(
        (axes.set_xlim, axes.set_ylim, axes.set_zlim),
        (axes.xaxis, axes.yaxis, axes.zaxis),
        middle,
        span,
        strict=True,
    ):
        limits(centre - length / 2, centre + length / 2)
        # fewer ticks on a short axis, or their labels overlap
        axis.set_major_locator(MaxNLocator(max(1, round(6 * length / span.max()))))
    axes.set_box_aspect(span, zoom=1.2)


def _add_panels(axes: Axes, quads: Array, color: object) -> None:
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    edges = GRAY if color in ("k", "black") else BLACK
    collection = Poly3DCollection(
        quads, facecolors=color, edgecolors=edges, linewidths=0.3
    )
    axes.add_collection3d(collection)


def _surface(
    new: Figures,
    number: int,
    quads: Array,
    color: object,
    title: str,
    view: tuple[float, float] = (45, 16),
) -> Axes:
    """A figure with the panels, seen as MATLAB's ``view(*view)``."""
    figure = new(number, title, (10, 7))
    axes = figure.add_subplot(projection="3d")
    _add_panels(axes, quads, color)
    _equal_axes(axes, quads.reshape(-1, 3))
    axes.set(xlabel="X-axis (m)", ylabel="Y-axis (m)", zlabel="Z-axis (m)")
    axes.set_title(title)
    azimuth, elevation = view
    axes.view_init(elev=elevation, azim=azimuth - 90)
    return axes


def _waterline_points(new: Figures, number: int, panels: Array) -> None:
    """The vertices on z = 0 and, in red, those that only one panel has."""
    points = panels.reshape(-1, 3)
    points = points[np.abs(points[:, 2]) < 0.001]
    points = points[np.argsort(points[:, 0], kind="stable")]
    figure = new(number, "Points on the waterline", (10, 6))
    axes = panel(figure, 1, 1, 1, xlabel="X-axis (m)", ylabel="Y-axis (m)")
    x, y = points[:, 0], points[:, 1]
    axes.plot(x, y, ".", color=BLUE)
    axes.plot(x, -y, ".", color=BLUE)
    if x.size > 2:
        _, index, count = np.unique(x, return_inverse=True, return_counts=True)
        single = count[index.ravel()] == 1
        single[[0, -1]] = False  # the ends of the hull
        axes.plot(x[single], y[single], "o", color=RED, markerfacecolor="none")
    axes.set_aspect("equal", adjustable="datalim")


def _wamitgdf(
    new: Figures,
    data: Mapping,
    title: str,
    color: object,
    number: int,
    waterline: int,
    half: int,
) -> None:
    mirror = half != 1 and data["ISY"] == 1
    _surface(new, number, _quads(data["panels"], mirror), color, title)
    if waterline == 1:
        _waterline_points(new, number + 1, data["panels"])


def plot_wamitgdf(
    filename: str | Path,
    colorcode: object = _PALE_BLUE,
    figno: int = 1,
    waterline: int = 0,
    half: int = 0,
    basename: str | Path | None = None,
    display: bool = True,
) -> dict[int, Figure]:
    """Plot a low-order GDF file in 3-D, in figure ``figno``.

    With ``waterline=1``, figure ``figno + 1`` shows the points on the
    waterline. ``half=1`` draws the panels of the file without their mirror
    images. ``read_gdf`` returns the data.

    MATLAB documentation
    --------------------
    From ``HYDRO/utils/gdf/plot_wamitgdf.m``:

    PLOT_WAMITGDF (MSS Hydro)

    Plot Wamit low-order geometry files (*.gdf) of ships and rigs in 3D.
    GDF-file format:

    header
    ULEN GRAV
    ISX ISY
    NPAN
    X1(1) Y1(1) Z1(1) X2(1) Y2(1) Z2(1) X3(1) Y3(1) Z3(1) X4(1) Y4(1) Z4(1)
    X1(2) Y1(2) Z1(2) X2(2) Y2(2) Z2(2) X3(2) Y3(2) Z3(2) X4(2) Y4(2) Z4(2)
    .
    . . . . . . . . . . . . . . . . . . . . . . . X4(NPAN) Y4(NPAN) Z4(NPAN)

    Examples:

    >> plot_wamitgdf(filename,colorcode,figno,waterline,half);

    >> plot_wamitgdf(filename);  plot filename.gdf in Figure 1 with default color
    >> gdf_data = plot_wamitgdf(filename);  returns data in table gdf_data

    Use the following command to check/debug the free surface points needed to
    remove irregular frequencies in Wamit (IRR = 3, see the Wamit manual)

    >> plot_wamitgdf(filename,colorcode,figno,1);
    -------------------------------------------------------------------------
    Inputs:
       filename:    Low-order Wamit GDF file without extension
       colorcode:   'r','g','b','c','m','y','w','k' or colormaps [0 0 1] etc.
       figno:       figure number
       waterline:   optional flag used to plot free surface points
       half:        optional, use 1 to plot GDF data (no mirror)
                              for Veres data. Octopus data always has mirror

    Output:
       gdf_data:    Table dimension N x 12 of Wamit panels where N is the
                    number of panels given by 3x4=12 points on each line

    -------------------------------------------------------------------------
    Original author: Thor I. Fossen and Ø. N. smogeli
    Date:   2005-09-01

    Revisions: 2005-10-20 (TIF): handles both WAMIT GDF-data formats, e.g.:
                                 1 point on each line
                                 4 points on each line
               2008-01-12 (TIF): improved handling of text strings
    _________________________________________________________________________

    MSS HYDRO is a Matlab toolbox for guidance, navigation and control.
    The toolbox is part of the Marine Systems Simulator (MSS).
    """
    data = read_gdf(filename)
    title = f"3D Visualization of the Wamit file: {_file(filename, '.gdf').name}"
    with figures(basename, display) as new:
        _wamitgdf(new, data, title, colorcode, figno, waterline, half)
    return new.figures


def plot_wamitidf(
    filename: str | Path,
    colorcode: object = "b",
    figno: int = 1,
    basename: str | Path | None = None,
    display: bool = True,
) -> dict[int, Figure]:
    """Plot the free-surface panels of an IDF file, with their mirror images.

    MATLAB documentation
    --------------------
    From ``HYDRO/utils/gdf/plot_wamitidf.m``:

    PLOT_WAMITIDF (MSS HYDRO)

    Plot Wamit geometry files (*.gdf) of ships and rigs in 3D

    Examples:

    >> plot_wamitidf(filename,colorcode,figno)

    >> plot_wamitidf(filename);  plot filename.gdf in Figure 1 with default color

    -------------------------------------------------------------------------
    Inputs:
       filename:    Wamit IDF file without extension
       colorcode:   'r','g','b','c','m','y','w','k' or colormaps [0 0 1] etc.
       figno:       figure number

    -------------------------------------------------------------------------
    Original author: Thor I. Fossen and Ø. N. smogeli
    Date:      2005-09-06
    Revisions:
    _________________________________________________________________________

    MSS HYDRO is a Matlab toolbox for guidance, navigation and control.
    The toolbox is part of the Marine Systems Simulator (MSS).
    """
    path = _file(filename, ".idf")
    lines = path.read_text(encoding="latin-1").splitlines()
    panels = int(_leading_numbers(lines[3])[0])
    values = _vertices(lines[4:], path)
    if values.size < 12 * panels:
        raise ValueError(f"{path} has fewer than {panels} panels")
    title = f"3D Visualization of the auto-generated Wamit file: {path.name}"
    with figures(basename, display) as new:
        quads = _quads(values[: 12 * panels], mirror=True)
        _surface(new, figno, quads, colorcode, title)
    return new.figures


def plot_tecplot(
    filename: str | Path,
    colorcode: object = "black",
    figno: int = 1,
    basename: str | Path | None = None,
    display: bool = True,
) -> dict[int, Figure]:
    """Plot the panels of a Tecplot ``*_pan.dat`` file that WAMIT writes.

    MATLAB documentation
    --------------------
    From ``HYDRO/utils/gdf/plot_tecplot.m``:

    PLOT_TECPLOT (MSS HYDRO)

    Plot Tecplot geometry files (*_pan.dat) for semisubs in 3D
    This file is generated by WAMIT (se example 15)

    Examples:

    >> plot_tecplot(filename,colorcode,figno);
    >> plot_tecplot('test15_pan','black',1);       % WAMIT Example 15

    -------------------------------------------------------------------------
    Inputs:
       filename:    Wamit generated Tecplot file without extension
       colorcode:   'r','g','b','c','m','y','w','k' or colormaps [0 0 1] etc.
       figno:       figure number

    -------------------------------------------------------------------------
    Original author: Thor I. Fossen
    Date:      2005-09-24
    Revisions:
    _________________________________________________________________________

    MSS HYDRO is a Matlab toolbox for guidance, navigation and control.
    The toolbox is part of the Marine Systems Simulator (MSS).
    """
    path = _file(filename, ".dat")
    lines = path.read_text(encoding="latin-1").splitlines()
    values = _vertices(
        [line for line in lines if not line.lstrip().lower().startswith("zone")], path
    )
    if values.size < 12 or values.size % 3:
        raise ValueError(f"{path} must hold panels of 4 points")
    quads = values[: values.size // 12 * 12].reshape(-1, 4, 3)
    title = f"3D Visualization of Tecplot data file: {path.name}"
    with figures(basename, display) as new:
        _surface(new, figno, quads, colorcode, title, (30, 30))
    return new.figures


def plot_panel(
    no: int, gdf_data: ArrayLike, colorcode: object = "b", axes: Axes | None = None
) -> Axes:
    """Add the panel ``gdf_data[no]`` to 3-D ``axes``, by default the current ones.

    MATLAB documentation
    --------------------
    From ``HYDRO/utils/gdf/plot_panel.m``:

    PLOT_PANEL (MSS HYDRO)

    Plot Wamit panels from *.gdf file, see plot_wamitgdf.m

    >> plot_panel(n,gdf_data,colorcode)

    -------------------------------------------------------------------------
    Inputs:
       no:           line number to be plotted, that is gdf_data(no,:)
       colorcode:    'r','g','b','c','m','y','w','k' or colormaps [0 0 1] etc.
       gdf_data(:,:) table dimension N x 12 of Wamit panel data

    -------------------------------------------------------------------------
    Original author: Thor I. Fossen and Ø. N. smogeli
    Date:      2005-09-01
    Revisions:
    _________________________________________________________________________

    MSS HYDRO is a Matlab toolbox for guidance, navigation and control.
    The toolbox is part of the Marine Systems Simulator (MSS).
    """
    quad = np.asarray(gdf_data, dtype=float)[no].reshape(1, 4, 3)
    if axes is None:
        _matplotlib()
        import matplotlib.pyplot as plt

        figure = plt.gcf()
        found = [a for a in figure.axes if a.name == "3d"]
        axes = found[0] if found else figure.add_subplot(projection="3d")
    previous = np.transpose([axes.get_xlim(), axes.get_ylim(), axes.get_zlim()])
    used = axes.has_data() or bool(axes.collections)
    _add_panels(axes, quad, colorcode)
    points = np.concatenate((quad[0], previous)) if used else quad[0]
    _equal_axes(axes, points)
    return axes


def plotGdf2body(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Plot the file of ``gdf2body``, with the plane through the new CG (figure 1)."""
    title = f"3D Visualization of the Wamit file: {Path(data['filename']).name}"
    z = data["CG"][2]
    plane = np.array([[[-60, -20, z], [60, -20, z], [60, 20, z], [-60, 20, z]]])
    hull = _quads(data["panels"], data["ISY"] == 1)
    with figures(basename, display) as new:
        axes = _surface(new, 1, hull, "blue", title)
        _add_panels(axes, plane, "green")
        _equal_axes(axes, np.concatenate((hull, plane)).reshape(-1, 3))
    return new.figures


def plotGdf_edit(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Plot the file before (figures 1, 2) and after ``gdf_edit`` (3, 4).

    Each pair is the hull and the points on its waterline.
    """
    with figures(basename, display) as new:
        for number, key, color, title in (
            (1, "original", "b", "Before gdf_edit"),
            (3, "panels", "g", "After gdf_edit"),
        ):
            shown = {"panels": data[key], "ISY": data["ISY"]}
            _wamitgdf(new, shown, title, color, number, 1, 0)
    return new.figures


def plotGdf_waterline(
    data: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Plot the hull before (figure 1) and after ``gdf_waterline`` (figure 2)."""
    with figures(basename, display) as new:
        for number, key, color, title in (
            (1, "original", "b", "Original hull"),
            (2, "panels", "g", f"Below the draft of {data['draft']:g} m"),
        ):
            quads = _quads(data[key], data["ISY"] == 1)
            if data["ISX"] == 1:
                quads = np.concatenate((quads, quads * [-1, 1, 1]))
            _surface(new, number, quads, color, title)
    return new.figures
