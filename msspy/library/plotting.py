"""Figure handling and drawing helpers shared by the plot functions.

The plot functions are beside the code that computes their data: ``plotSIMname``
in the module of ``SIMname``, ``plotExName`` in that of ``exName``, and those of
the demos in ``msspy.demos``. All of them have the arguments
``(data, basename=None, display=True)`` and return their figures by number.

Matplotlib is only imported when a figure is drawn, so that the rest of the
package works without it: ``pip install matplotlib``.
"""

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure
else:  # the names in the hints of the plot functions, without the import
    Axes = Figure = Any

Array = NDArray[np.float64]


def _matplotlib() -> ModuleType:
    try:
        import matplotlib
    except ImportError as error:
        message = "Plotting needs Matplotlib: pip install matplotlib"
        raise ImportError(message) from error
    return matplotlib


# A colour-blind tested palette; the names follow the MATLAB colour letters
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
MAGENTA, GREEN, VIOLET, RED = "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"
BLACK, GRAY = "#191919", "#888888"

_COLOURS = [BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED]
_STYLE = {
    "axes.edgecolor": GRAY,
    "axes.grid": True,
    "axes.titlesize": 11,
    "font.size": 10,
    "grid.color": "#dddddd",
    "grid.linewidth": 0.6,
    "legend.fontsize": 9,
    "lines.linewidth": 1.5,
}

DPI = 300


class Figures:
    """The figures of one plot call, by their MATLAB figure number."""

    def __init__(self, display: bool) -> None:
        self.display = display
        self.figures: dict = {}

    def __call__(self, number: int, name: str, size: tuple = (9, 6)) -> Figure:
        """Return a new figure with the MATLAB number ``number``."""
        options = {"figsize": size, "layout": "constrained"}
        if self.display:
            import matplotlib.pyplot as plt

            figure = plt.figure(**options)
            figure.canvas.manager.set_window_title(name)
        else:  # not registered with pyplot: no window and nothing to close
            from matplotlib.figure import Figure

            figure = Figure(**options)
        self.figures[number] = figure
        return figure


@contextmanager
def figures(basename: str | Path | None, display: bool) -> Iterator[Figures]:
    """Collect figures, then save them as PNG files and show them.

    With ``basename``, figure ``n`` is saved at 300 dpi as
    ``<basename>_fig<n>.png``. With ``display``, ``matplotlib.pyplot.show``
    is called.
    """
    mpl = _matplotlib()
    from cycler import cycler  # installed with Matplotlib

    if display:  # before rc_context, which could undo the choice of a backend
        import matplotlib.pyplot as plt
    with mpl.rc_context(_STYLE | {"axes.prop_cycle": cycler(color=_COLOURS)}):
        new = Figures(display)
        yield new
        if basename is not None:
            Path(basename).parent.mkdir(parents=True, exist_ok=True)
            for number, figure in new.figures.items():
                figure.savefig(f"{basename}_fig{number}.png", dpi=DPI)
    if display:
        plt.show()


def panel(
    figure: Figure, rows: int, cols: int, index: int | tuple[int, int], **labels: Any
) -> Axes:
    """Add ``subplot(rows, cols, index)`` with the given title and axis labels."""
    axes = figure.add_subplot(rows, cols, index)
    axes.set(**labels)
    return axes


def legend(axes: Axes, *args: Any, **kwargs: Any) -> None:
    """Place the legend at the upper right, MATLAB's ``northeast``."""
    axes.legend(*args, loc="upper right", **kwargs)


def limit_lines(
    axes: Axes,
    t: Array,
    value: float | np.integer,
    color: str = BLACK,
    style: str = "-",
    label: str | None = None,
) -> None:
    """Draw the horizontal lines ``+value`` and ``-value`` over the whole run."""
    ends = [0, t[-1]]
    axes.plot(ends, [value, value], style, color=color, linewidth=1, label=label)
    axes.plot(ends, [-value, -value], style, color=color, linewidth=1)


def stack(
    figure: Figure,
    t: Array,
    signals: Sequence[Array] | Array,
    names: Sequence[str],
    *,
    as_title: bool = True,
    legends: bool = False,
) -> list[Axes]:
    """Draw one signal per row, named in the title, y label or legend."""
    panels = []
    for row, (signal, name) in enumerate(zip(signals, names, strict=True)):
        axes = panel(figure, len(names), 1, row + 1, xlabel="Time (s)")
        axes.plot(t, signal, label=name)
        if legends:
            legend(axes)
        elif as_title:
            axes.set_title(name)
        else:
            axes.set_ylabel(name)
        panels.append(axes)
    return panels


def straight_lines_and_circles(
    axes: Axes, north: Array, east: Array, R_switch: float
) -> None:
    """Draw the waypoint legs and the switching circles of the waypoints."""
    for i in range(len(north) - 1):
        axes.plot(
            [east[i], east[i + 1]],
            [north[i], north[i + 1]],
            "--",
            color=RED,
            label="Straight-line path" if i == 0 else None,
        )
    theta = np.linspace(0, 2 * np.pi, 100)
    for i in range(len(north)):
        axes.plot(
            R_switch * np.sin(theta) + east[i],
            R_switch * np.cos(theta) + north[i],
            color=BLACK,
            label="Waypoint reference radius" if i == 0 else None,
        )


def wave_spectrum(axes: Axes, environment: Mapping) -> None:
    """Draw the wave spectrum for 0, 45 and 90 degrees, and the peak frequency."""
    Omega = np.asarray(environment["Omega"])
    S_M = np.asarray(environment["S_M"]).reshape(Omega.size, -1)
    w0 = environment["w0"]
    if environment["spreadingFlag"]:
        n = len(environment["mu"])
        directions = (
            (n // 2 - 1, BLUE, ">", r"$\mu = 0$ deg"),
            (n // 4 - 1, BLACK, "o", r"$\mu = 45$ deg"),
            (n - 1, GREEN, None, r"$\mu = 90$ deg"),
        )
        for index, color, marker, label in directions:
            axes.plot(
                Omega,
                S_M[:, index],
                color=color,
                marker=marker,
                markersize=5,
                linewidth=2 if marker is None else 1.5,
                label=label,
            )
    else:
        axes.plot(Omega, S_M[:, 0], color=BLUE, label=r"$S(\omega)$")
    axes.plot(
        [w0, w0],
        [S_M.min(), S_M.max()],
        "-.",
        color=RED,
        label=rf"$\omega_0 = {w0:g}$ rad/s",
    )
    legend(axes)
    axes.set(
        xlabel="Omega (rad/s)",
        ylabel=r"m$^2$ s",
        title=f"{environment['spectrumType']} spectrum",
    )


def sea_state(environment: Mapping) -> str:
    """Return the wave direction, height and peak frequency for a title."""
    return (
        rf"$\beta_{{wave}}$ = {np.rad2deg(environment['beta_wave']):g}°, "
        rf"$H_s$ = {environment['Hs']:g} m and "
        rf"$\omega_0$ = {environment['w0']:g} rad/s"
    )


def _image_path(imageFile: str | Path) -> Path | None:
    """The file ``imageFile``, or that name among the images of MSS.

    The images are not part of the package: they are found in the ``upstream``
    submodule of a source checkout.
    """
    path = Path(imageFile)
    if path.is_file():
        return path
    if path.parent == Path():
        craft = Path(__file__).parents[2] / "upstream" / "MSS" / "CRAFT"
        for kind in ("AUV", "USV", "SHIP", "ROV"):
            candidate = craft / kind / "models" / "figs" / path
            if candidate.is_file():
                return candidate
    return None


def displayVehicleData(
    vehicleName: str,
    vehicleData: Mapping | Sequence,
    imageFile: str | Path | None = None,
    figNo: int = 1,
    largePhoto: bool = False,
    basename: str | Path | None = None,
    display: bool = True,
) -> dict[int, Figure]:
    """A figure with the particulars of a vehicle and its picture.

    ``vehicleData`` is a dictionary, or names and values in turn as in MATLAB.
    ``imageFile`` is a path, or the name of an image of MSS such as
    ``"remus100.jpg"``; the figure says so if it is not found.

    MATLAB documentation
    --------------------
    From ``CRAFT/SHIP/models/utils/displayVehicleData.m``:

    displayVehicleData(vehicleName, vehicleData, imageFile, figNo) displays
    the vehicle main characteristics and an image of the vehicle.

    Inputs:
      vehicleName - A string representing the name of the vehicle
      vehicleData - A cell array of key-value pairs representing the vehicle's
                    characteristics
      imageFile   - Vehicle image name or explicit path. Names are resolved in
                    CRAFT/<type>/models/figs/ before searching the MATLAB path.
      figNo       - Figure number
      largePhoto  - Optional flag to use a larger image and figure window

    Original author: Thor I. Fossen
    Date:       2024-06-07
    Revisions:
      2026-10-26 Prefer craft image folders; retain path lookup for older callers.
      2026-12-03 Fit large photos below the text when the window is resized.
    """
    if isinstance(vehicleData, Mapping):
        entries = list(vehicleData.items())
    elif len(vehicleData) % 2 == 0:
        entries = list(zip(vehicleData[::2], vehicleData[1::2], strict=True))
    else:
        raise ValueError("vehicleData must hold a value for each name")
    text = "\n".join(f"{name:<25} : {value}" for name, value in entries)
    size = (6.6, 6.0) if largePhoto else (4.8, 4.2)
    left, bottom, width, height = (
        (0.08, 0.06, 0.84, 0.49) if largePhoto else (0.15, 0.10, 0.70, 0.33)
    )
    # the image goes below the text, however many lines there are
    text_bottom = 0.81 - len(entries) * 11 * 1.45 / 72 / size[1]
    height = max(0.05, min(height, text_bottom - 0.02 - bottom))

    with figures(basename, display) as new:
        figure = new(figNo, vehicleName, size)
        figure.set_layout_engine("none")  # the positions are those of MATLAB
        figure.set_facecolor("white")
        plain = {"family": "monospace", "va": "top", "parse_math": False}
        heading = f"MSS Toolbox\n{vehicleName}"
        figure.text(0.06, 0.954, heading, size=13, weight="bold", **plain)
        figure.text(0.06, 0.81, text, size=11, **plain)
        if imageFile is not None:
            path = _image_path(imageFile)
            axes = figure.add_axes((left, bottom, width, height))
            axes.set_axis_off()
            if path is None:
                missing = f"Image not found:\n{imageFile}"
                axes.text(0, 0.5, missing, color="red", family="monospace")
            else:
                from matplotlib.image import imread

                axes.imshow(imread(path))
    return new.figures
