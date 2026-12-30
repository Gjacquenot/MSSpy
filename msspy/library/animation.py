"""Animations that replay a simulation once it has run.

``animateShip`` ports ``LIBRARY/maneuvering/animateShip.m``. The animations of
a simulation are beside its plot function: ``animateSIMname`` is in the module
of ``SIMname``. All of them return a Matplotlib ``FuncAnimation``; with
``basename`` they save it as ``<basename>_anim.gif``, and ``display`` shows it.

Matplotlib is only imported when an animation is drawn.
"""

from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import ArrayLike

from .plotting import BLUE, Figure, Figures, figures, panel

if TYPE_CHECKING:
    from matplotlib.animation import FuncAnimation
else:  # the name in the hints, without the import
    FuncAnimation = Any

FPS = 20  # frames per second, on screen and in the file
GIF_DPI = 80

# Hull outline in BODY, (forward, starboard) for a ship of length 1
_HULL = np.array([[0.5, 0], [0.2, 0.15], [-0.5, 0.15], [-0.5, -0.15], [0.2, -0.15]])


def replay(
    setup: Callable[[Figure], Callable[[int], None]],
    frames: int,
    name: str = "Animation",
    size: tuple = (7, 7),
    basename: str | Path | None = None,
    display: bool = True,
) -> FuncAnimation:
    """Animate the figure that ``setup`` prepares.

    ``setup(figure)`` adds the artists and returns ``draw(i)``, which updates
    them for the frame ``i``, from 0 to ``frames - 1``. Keep a reference to the
    returned animation for as long as it is shown.
    """
    with figures(None, False):  # the style of the plots; nothing is shown here
        if display:  # before the figure, so that pyplot chooses its backend
            import matplotlib.pyplot as plt
        from matplotlib.animation import FuncAnimation, PillowWriter

        figure = Figures(display)(1, name, size)
        draw = setup(figure)
        animation = FuncAnimation(figure, draw, frames=frames, interval=1000 / FPS)
        if basename is not None:
            Path(basename).parent.mkdir(parents=True, exist_ok=True)
            animation.save(
                f"{basename}_anim.gif", writer=PillowWriter(fps=FPS), dpi=GIF_DPI
            )
    if display:
        plt.show()
    return animation


def animateShip(
    xPath: ArrayLike,
    yPath: ArrayLike,
    shipSize: float = 0.1,
    lineColor: str = BLUE,
    *,
    psi: ArrayLike | None = None,
    time: ArrayLike | None = None,
    title: str = "North-East positions",
    basename: str | Path | None = None,
    display: bool = True,
) -> FuncAnimation:
    """Move a ship along the path with North ``xPath`` and East ``yPath``.

    The ship is a hull outline whose length is ``shipSize`` times the larger
    extent of the path. It points to the yaw angles ``psi`` (rad), or along the
    path without them. ``time`` (s) is shown in the title. ``figNo`` of MATLAB
    is left out.

    MATLAB documentation
    --------------------
    From ``LIBRARY/maneuvering/animateShip.m``:

    The function animateShip(xPath, yPath, shipSize, lineColor, figNo)
    animates a viking ship moving along a specified path on a North-East
    (y-x) plot. The function takes a path defined by North (yPath) and East
    (xPath) coordinates,animates a viking ship image moving along this path,
    and scales the ship size based on the specified proportion of the plot
    width. The path and ship are plotted on a figure identified by figNo,
    allowing for visualization of navigational paths. It is recommended to
    remove the persistent variables by adding 'clear animateShip' on top of
    your script.

    Inputs:
      xPath     - x coordinates of the path (1xN vector)
      yPath     - y coordinates of the path (1xN vector)
      shipSize  - Proportion of the plot width that the ship's width should
                  occupy (scalar)
      lineColor - Color of the path line (string or RGB vector)
      figNo     - Figure number for plotting (scalar)

    Example usage:
      animateShip([0 1 2 3], [0 1 4 9], 0.1, 'b', 1)
      This will animate a ship along a specified path in figure 1, with the
      path colored blue and the ship's width being 5% of the plot's width.

    Dependencies:
      Requires the image file 'viking.png' located in the MSS/GNC/utils
      directory.

    Original author: Thor I. Fossen
    Date:      2024-03-27
    Revisions:
      2024-05-09 : Use which('viking.png') to find the path in Matlab and Octave.

    Note: Downsampling is applied if the path contains more than 200 points
    to improve performance. The ship is automatically scaled and oriented to
    follow the path direction.
    """
    north = np.ravel(np.asarray(xPath, dtype=float))
    east = np.ravel(np.asarray(yPath, dtype=float))
    if north.size != east.size or north.size < 2:
        raise ValueError("xPath and yPath must have the same length, at least 2")
    if psi is None:
        psi = np.arctan2(np.gradient(east), np.gradient(north))
    psi = np.ravel(np.asarray(psi, dtype=float))
    time = None if time is None else np.ravel(time)
    if psi.size != north.size or (time is not None and time.size != north.size):
        raise ValueError("psi and time must have the length of the path")

    # The downsampling of MATLAB, to about 200 positions
    step = max(1, int(np.floor(north.size / 200 + 0.5)))
    north, east, psi = north[::step], east[::step], psi[::step]
    time = None if time is None else time[::step]
    hull = _HULL * shipSize * max(np.ptp(north), np.ptp(east), 1.0)

    def setup(figure: Figure) -> Callable[[int], None]:
        from matplotlib.patches import Polygon

        axes = panel(figure, 1, 1, 1, xlabel="East (m)", ylabel="North (m)")
        axes.plot(east, north, color="#cccccc", linewidth=1)
        (track,) = axes.plot([], [], color=lineColor, linewidth=2)
        ship = axes.add_patch(Polygon(np.zeros((5, 2)), color=lineColor, zorder=3))
        axes.set_aspect("equal", adjustable="datalim")
        axes.margins(0.15)

        def draw(i: int) -> None:
            c, s = np.cos(psi[i]), np.sin(psi[i])
            corners_north = north[i] + c * hull[:, 0] - s * hull[:, 1]
            corners_east = east[i] + s * hull[:, 0] + c * hull[:, 1]
            ship.set_xy(np.column_stack((corners_east, corners_north)))
            track.set_data(east[: i + 1], north[: i + 1])
            axes.set_title(title if time is None else f"{title} at {time[i]:.0f} s")

        return draw

    return replay(setup, north.size, "Ship animation", (7, 7), basename, display)
