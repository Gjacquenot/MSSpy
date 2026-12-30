"""Plots of hydrodynamic data, ported from MSS ``HYDRO``.

Each function takes a ``vessel`` structure, as ``loadVessel`` returns it, then
the arguments of MATLAB, and ``basename`` and ``display`` as the other plot
functions do: with ``basename``, figure ``n`` is saved as
``<basename>_fig<n>.png``. They return the figures by number. Speed indices
start at 0.

Matplotlib is only imported when a figure is drawn.
"""

from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..library.plotting import (
    BLACK,
    BLUE,
    MAGENTA,
    RED,
    Axes,
    Figure,
    Figures,
    figures,
    legend,
    panel,
)

Array = NDArray[np.float64]

_DOF = ("Surge", "Sway", "Heave", "Roll", "Pitch", "Yaw")
_LONGITUDINAL, _LATERAL = (0, 2, 4), (1, 3, 5)
_MARKERS = ("*", "o", "<", "x", "s", "d", "^", "v", ">", "+", "p", "h")
_STYLES = ("-", "--", ":", "-.")
# The headings 0, 30, ..., 180 deg of data with one heading every 10 deg
_EVERY_30_DEG = tuple(range(0, 19, 3))


def _matrix(vessel: Mapping, name: str) -> Array:
    """``vessel[name]`` with the shape (6, 6, frequencies, speeds)."""
    values = np.asarray(vessel[name], dtype=float)
    while values.ndim < 4:
        values = values[..., None]
    return values


def _speed(velno: int, count: int) -> int:
    if not 0 <= velno < count:
        raise ValueError(f"velno must be between 0 and {count - 1}")
    return velno


def _rao(vessel: Mapping, kind: str, velno: int = 0) -> tuple[Array, list, list]:
    """``(w, amp, phase)`` of ``vessel[kind]`` at one speed, six degrees of freedom."""
    rao = vessel[kind]
    out = []
    for key in ("amp", "phase"):
        values = [np.asarray(rao[key][dof], dtype=float) for dof in range(6)]
        count = values[0].shape[2] if values[0].ndim == 3 else 1
        velno = _speed(velno, count)
        out.append([v[:, :, velno] if v.ndim == 3 else v for v in values])
    return np.ravel(rao["w"]).astype(float), out[0], out[1]


def _x_axis(w: Array, x_axis: str) -> tuple[Array, str]:
    if x_axis == "rads":
        return w, "Wave frequency (rad/s)"
    if x_axis == "s":
        return 2 * np.pi / w, "Period (s)"
    if x_axis == "hz":
        return w / (2 * np.pi), "Wave frequency (Hz)"
    raise ValueError("x_axis must be 'rads', 's' or 'hz'")


def _all_headings(amp: Array) -> None:
    if amp.shape[1] != 36:
        raise ValueError("The data must have the headings 0 to 350 deg, every 10 deg")


def _every_30_deg(axes: Axes, x: Array, values: Array) -> None:
    for column in _EVERY_30_DEG:
        axes.plot(x, values[:, column], label=f"{10 * column} deg")
    axes.legend(loc="best", fontsize=8, ncols=2)


def plotTF(
    vessel: Mapping,
    type: str,
    x_axis: str,
    velno: int = 0,
    basename: str | Path | None = None,
    display: bool = True,
) -> dict[int, Figure]:
    """Plot the RAO transfer functions, one figure per degree of freedom.

    ``type`` is ``"motion"`` (figures 70 to 75) or ``"force"`` (80 to 85) and
    ``x_axis`` is ``"rads"``, ``"s"`` or ``"hz"``. The data must have one
    heading every 10 deg.

    MATLAB documentation
    --------------------
    From ``HYDRO/utils/plotTF.m``:

    plotTF plots the motion or force RAO transfer functions

      plotTF(vessel,type,x_axis, velno)

      plotTF(vessel,'motion','rads',1)    - rad/s
      plotTF(vessel,'force','s',1)        - period in seconds
      plotTF(vessel,'force','hz',1)       - 1/s

    Inputs:
       vessel: MSS vessel structure
       type   {'motion','force'}  motion or force RAO
       x_axis {'rads','s','hz'}
       velno  (optionally):  speed number

    Original author: Thor I. Fossen
    Date:      2005-11-26
    Revisions:
    """
    if type == "motion":
        first, scales, units = 70, (1.0, 180 / np.pi), ("m", "deg")
    elif type == "force":
        first, scales, units = 80, (1e-3, 1e-3), ("kN", "kNm")
    else:
        raise ValueError("type must be 'motion' or 'force'")
    w, amp, phase = _rao(vessel, f"{type}RAO", velno)
    _all_headings(amp[0])
    x, xlabel = _x_axis(w, x_axis)
    title = f"{type.capitalize()} RAO amplitude and phase:"
    with figures(basename, display) as new:
        for dof, name in enumerate(_DOF):
            figure = new(first + dof, f"{type.capitalize()} RAO, {name}", (9, 7))
            top = panel(figure, 2, 1, 1, xlabel=xlabel, ylabel=units[dof // 3])
            top.set_title(f"{title} {name.upper()}")
            _every_30_deg(top, x, scales[dof // 3] * amp[dof])
            bottom = panel(figure, 2, 1, 2, xlabel=xlabel, ylabel="deg")
            _every_30_deg(bottom, x, np.rad2deg(np.unwrap(phase[dof], axis=0)))
    return new.figures


def _wd(
    new: Figures, vessel: Mapping, x_axis: str, velno: int, targetFigure: int
) -> None:
    drift = vessel.get("drift")
    if drift is None or "w" not in drift or "coeff" not in drift:
        raise ValueError("The vessel has no vessel['drift'] wave-drift coefficients")
    if len(drift["coeff"]) != 3:
        raise ValueError("vessel['drift']['coeff'] must be surge, sway and yaw")
    w = np.ravel(drift["w"]).astype(float)
    x, xlabel = _x_axis(w, x_axis)
    figure = new(targetFigure, "Mean wave drift", (9, 10))
    for row, (name, unit) in enumerate(
        (("SURGE", "kN/m^2"), ("SWAY", "kN/m^2"), ("YAW", "kNm/m^2"))
    ):
        values = np.asarray(drift["coeff"][row], dtype=float)
        if values.ndim == 2:
            values = values[:, :, None]
        _all_headings(values)
        axes = panel(figure, 3, 1, row + 1, xlabel=xlabel, ylabel=unit)
        axes.set_title(f"Signed mean wave-drift coefficient: {name}")
        _every_30_deg(axes, x, values[:, :, _speed(velno, values.shape[2])] / 1000)


def plotWD(
    vessel: Mapping,
    x_axis: str = "rads",
    velno: int = 0,
    targetFigure: int = 100,
    basename: str | Path | None = None,
    display: bool = True,
) -> dict[int, Figure]:
    """Plot the mean wave-drift coefficients in surge, sway and yaw.

    MATLAB documentation
    --------------------
    From ``HYDRO/utils/plotWD.m``:

    plotWD plots signed mean wave-drift coefficients in surge, sway and yaw.
    Uses the current vessel.drift.w/coeff structure.
    Coefficients are loads per squared incident-wave amplitude. Moments retain
    the reference origin of the supplied dataset.

       plotWD(vessel,x_axis,velno)

       plotWD(vessel,'s',1)      - Period in seconds
       plotWD(vessel,'hz',1)     - 1/s
       plotWD(vessel,'rads',1)   - rad/s

    Inputs:
       vessel: MSS vessel structure
       x_axis {'rads','s','hz'}
       velno  (optionally): speed number
       targetFigure: Optional plot figure.

    Original author: Thor I. Fossen
    Date:      2007-06-27
    Revisions:
    """
    with figures(basename, display) as new:
        _wd(new, vessel, x_axis, velno, targetFigure)
    return new.figures


def _bv(new: Figures, vessel: Mapping) -> None:
    power = vessel.get("powerBased", {})
    if "B_eq" not in power or "Bv" not in power:
        raise ValueError(
            "Run computeManeuveringModel before plotBv, for "
            "vessel['powerBased']['B_eq'] and ['Bv']"
        )
    B_eq = np.asarray(power["B_eq"], dtype=float).reshape(6, 6, -1)[:, :, 0]
    Bv = np.asarray(power["Bv"], dtype=float).reshape(6, 6, -1)[:, :, 0]
    B = _matrix(vessel, "B")[:, :, :, 0]
    w = np.ravel(vessel["freqs"]).astype(float)
    infinite = np.isclose(w, 10, rtol=0, atol=1e-9)  # VERES: 10 rad/s is infinity
    constant = [0, 10]
    for number, indices, name in (
        (50, _LONGITUDINAL, "Longitudinal damping"),
        (51, _LATERAL, "Lateral damping"),
    ):
        figure = new(number, name, (13, 10))
        for k, (i, j) in enumerate((i, j) for i in indices for j in indices):
            title = f"$B_{{{i + 1}{j + 1}}}$"
            axes = panel(figure, 3, 3, k + 1, xlabel="frequency (rad/s)", title=title)
            line = {"color": BLUE, "marker": "o", "markersize": 3}
            axes.plot(w[~infinite], B[i, j, ~infinite], label="B (potential)", **line)
            if infinite.any():
                point = {"linestyle": "none", "marker": "o", "color": RED}
                point["markerfacecolor"] = BLUE
                axes.plot(w[infinite], B[i, j, infinite], label=r"$B(\infty)$", **point)
            for value, color, style, label in (
                (B_eq[i, j], "#00a0b0", "-.", "$B_{eq}$"),
                (Bv[i, j], RED, "-", "$B_v$"),
                (B_eq[i, j] + Bv[i, j], MAGENTA, "-.", "$B_{eq}+B_v$"),
            ):
                axes.plot(
                    constant, [value, value], style, color=color, lw=2, label=label
                )
            axes.legend(loc="best", fontsize=7)


def plotBv(
    vessel: Mapping, basename: str | Path | None = None, display: bool = True
) -> dict[int, Figure]:
    """Plot the potential damping with the power-based B_eq, Bv and their sum.

    Figure 50 is longitudinal and 51 lateral. Run ``computeManeuveringModel``
    first.

    MATLAB documentation
    --------------------
    From ``HYDRO/plotBv.m``:

    plotBv plots the zero-speed potential damping and the constant
       power-based matrices B_eq, Bv and D = B_eq + Bv.

       plotBv(vessel)

    Input:
       vessel:  MSS vessel structure
       figures: Optional cell array of longitudinal and lateral plot figures.

    Original author: Thor I. Fossen
    Date:      2020-03-08
    Revisions: 2026-09-26 Added constant power-based damping overlays.
               2026-09-27 Removed the separate seakeeping vessel.Bv model.
                          Plot B(inf) as a separate red asterisk.
    """
    with figures(basename, display) as new:
        _bv(new, vessel)
    return new.figures


def _abc(new: Figures, vessel: Mapping, mtrx: str, velno: int | None) -> None:
    letter = mtrx.upper()
    if letter not in ("A", "B", "C"):
        raise ValueError("mtrx must be 'A', 'B' or 'C'")
    values = _matrix(vessel, letter)
    freqs = np.ravel(vessel["freqs"]).astype(float)
    velocities = np.ravel(vessel["velocities"]).astype(float)
    speeds = range(velocities.size)
    if velno is not None:
        speeds = [_speed(velno, velocities.size)]
    infinite = np.isclose(freqs, 10, rtol=0, atol=1e-9)
    base = {"A": 100, "B": 200, "C": 300}[letter]
    for speed in speeds:
        U = f"U = {velocities[speed]:.3g} m/s"
        figure = new(base + speed + 1, f"{letter} matrix, {U}", (11, 13))
        figure.suptitle(f"{letter} matrix, {U}")
        blocks = figure.subfigures(2, 1, hspace=0.04)
        for block, indices, name in zip(
            blocks,
            (_LONGITUDINAL, _LATERAL),
            ("Longitudinal: surge, heave, pitch", "Lateral: sway, roll, yaw"),
            strict=True,
        ):
            block.suptitle(f"{name} ({U})", fontweight="bold")
            for k, (i, j) in enumerate((i, j) for i in indices for j in indices):
                axes = panel(block, 3, 3, k + 1, xlabel="Frequency (rad/s)")
                axes.set_title(f"${letter}_{{{i + 1}{j + 1}}}$")
                curve = values[i, j, :, speed]
                axes.plot(
                    freqs[~infinite], curve[~infinite], "-o", color=BLUE, markersize=2
                )
                if infinite.any():
                    axes.plot(freqs[infinite], curve[infinite], "x", color=RED)


def plotABC(
    vessel: Mapping,
    mtrx: str,
    velno: int | None = None,
    basename: str | Path | None = None,
    display: bool = True,
) -> dict[int, Figure]:
    """Plot the A, B or C matrix against frequency, at one speed or at all.

    The figure of the speed ``velno`` is 101 + ``velno`` for A, 201 + ``velno``
    for B and 301 + ``velno`` for C, as in MATLAB.

    MATLAB documentation
    --------------------
    From ``HYDRO/plotABC.m``:

    plotABC plots A, B, or C as 3x3 longitudinal block on top of
    3x3 lateral block below, with an empty spacer row between them.

      plotABC(vessel,mtrx)       plots all speeds
      plotABC(vessel,mtrx,velno) plots one speed only

    Inputs:
      vessel : MSS vessel structure
      mtrx   : 'A' added mass
               'B' potential damping
               'C' restoring forces
      velno  : optional speed index
      figures: optional cell array with one target figure per plotted speed

    Longitudinal block indices: [1 3 5] x [1 3 5]
    Lateral block indices:      [2 4 6] x [2 4 6]

    Original author: Thor I. Fossen
    Date:   2026-04-05
    """
    with figures(basename, display) as new:
        _abc(new, vessel, mtrx, velno)
    return new.figures


def plotAB_eq(
    vessel: Mapping,
    mtrx: str,
    velNo: int = 0,
    basename: str | Path | None = None,
    display: bool = True,
) -> dict[int, Figure]:
    """Plot A or B against frequency, with the equivalent value at ``omega_p``.

    The figures are 100 and 101 for A, 200 and 201 for B. Run
    ``computeManeuveringModel`` first.

    MATLAB documentation
    --------------------
    From ``HYDRO/plotAB_eq.m``:

    plotAB_eq plots A_ij or B_ij versus frequency ω = vessel.freqs.
    Equivalent values are marked at the PM frequency parameter
    vessel.powerBased.omega_p. The PM spectrum peaks at about 0.877*omega_p.
    The equivalent added mass A_eq and damping B_eq matrices are computed by
    integrating the frequency-dependent hydrodynamic coefficients A(ω) and B(ω)
    using the wave spectrum S(ω, ω_p) as a weighting function,
    see computeManeuveringModel.m.

    The structure vessel.powerBased must be generated using:

    vessel = computeManeuveringModel(vessel, omega_p);

    Inputs:
      vessel - Structure with fields A, B, A_eq, B_eq, freqs, omega_p, velocities
      mtrx   - 'A' or 'B' to select added mass or damping matrices
      velNo  - Velocity index (1-based). Default is 1.

    Original author: Thor I. Fossen
    Date:   2025-03-10
    """
    if mtrx not in ("A", "B"):
        raise ValueError("Invalid matrix type. Use 'A' or 'B'.")
    power = vessel.get("powerBased", {})
    if f"{mtrx}_eq" not in power or "omega_p" not in power:
        raise ValueError("Run computeManeuveringModel before plotAB_eq")
    values = _matrix(vessel, mtrx)
    velNo = _speed(velNo, values.shape[3])
    omega_p = np.ravel(power["omega_p"]).astype(float)
    # (6, 6), or (6, 6, omega_p) or (6, 6, omega_p, speeds)
    equivalent = np.asarray(power[f"{mtrx}_eq"], dtype=float)
    equivalent = equivalent.reshape(6, 6, omega_p.size, -1)
    equivalent = equivalent[:, :, :, _speed(velNo, equivalent.shape[3])]
    freqs = np.ravel(vessel["freqs"]).astype(float)
    first, name = (100, "Added Mass") if mtrx == "A" else (200, "Damping")
    with figures(basename, display) as new:
        for offset, indices in enumerate((_LONGITUDINAL, _LATERAL)):
            figure = new(first + offset, f"Equivalent {name.lower()}", (13, 10))
            for k, (i, j) in enumerate((i, j) for i in indices for j in indices):
                label = f"${mtrx}_{{{i + 1}{j + 1}}}$"
                axes = panel(
                    figure, 3, 3, k + 1, xlabel=r"$\omega$ (rad/s)", ylabel=label
                )
                axes.set_title(f"{name} - {label} (Vel {velNo})")
                line = {"color": BLUE, "marker": "o", "markersize": 3}
                axes.plot(freqs, values[i, j, :, velNo], label="Raw data", **line)
                point = {"color": RED, "marker": "s"}
                axes.plot(omega_p, equivalent[i, j], label="Equivalent", **point)
                axes.legend(loc="best", fontsize=8)
    return new.figures


def plotAterms(
    t: ArrayLike,
    A_retard: ArrayLike,
    imp: ArrayLike,
    basename: str | Path | None = None,
    display: bool = True,
) -> dict[int, Figure]:
    """Compare retardation functions with their fitted impulse responses (figure 6).

    MATLAB takes these from its workspace: the times ``t``, ``A_retard`` of
    shape (6, 6, t) and the responses ``imp`` of shape (t, 6), for the elements
    33, 35, 22, 24, 11 and 26.

    MATLAB documentation
    --------------------
    From ``HYDRO/utils/plotting/plotAterms.m``:

    plotAterms plots the CA terms (speed dependent terms)
    _________________________________________________________________________

    MSS HYDRO is a Matlab toolbox for guidance, navigation and control.
    The toolbox is part of the Marine Systems Simulator (MSS).
    """
    t = np.ravel(t).astype(float)
    A_retard = np.asarray(A_retard, dtype=float)
    imp = np.asarray(imp, dtype=float)
    if A_retard.shape != (6, 6, t.size) or imp.shape != (t.size, 6):
        raise ValueError("A_retard must be (6, 6, t) and imp (t, 6)")
    with figures(basename, display) as new:
        figure = new(6, "Retardation functions", (9, 8))
        elements = ((3, 3), (3, 5), (2, 2), (2, 4), (1, 1), (2, 6))
        for k, (i, j) in enumerate(elements):
            label = f"$A_{{{i}{j}}}$"
            axes = panel(figure, 3, 2, k + 1, xlabel="time (s)", ylabel=label)
            axes.plot(t, A_retard[i - 1, j - 1], color=BLUE)
            axes.plot(t, imp[:, k], color=RED)
    return new.figures


def plot_speedterms(
    vessel: Mapping,
    Anew: ArrayLike,
    Bnew: ArrayLike,
    basename: str | Path | None = None,
    display: bool = True,
) -> dict[int, Figure]:
    """Plot ``Anew`` and ``Bnew`` against frequency and speed.

    The figures of ``plotABC`` for each speed (101, ..., 201, ...) and, with
    several speeds, figures 1 to 4 that compare them: A longitudinal and
    lateral, then B. B44 includes ``vessel["roll"]["Bv44"]``, if present.

    MATLAB documentation
    --------------------
    From ``HYDRO/utils/plotting/plot_speedterms.m``:

    >> plot_speedterms(vessel,Anew,Bnew) plots added mass and damping
       versus frequency and speed

    Original author: Thor I. Fossen
    Date:      2005-04-18
    Revisions:
    _________________________________________________________________________

    MSS HYDRO is a Matlab toolbox for guidance, navigation and control.
    The toolbox is part of the Marine Systems Simulator (MSS).
    """
    new_terms = {
        "A": np.asarray(Anew, dtype=float),
        "B": np.asarray(Bnew, dtype=float),
        "freqs": vessel["freqs"],
        "velocities": vessel["velocities"],
    }
    velocities = np.ravel(vessel["velocities"]).astype(float)
    if velocities.size > 5:
        raise ValueError("The maximum number of velocities is 5")
    freqs = np.ravel(vessel["freqs"]).astype(float)
    styles = (("-", "#008a17"), ("-", BLUE), ("-", BLACK), ("-", RED), ("-", "#f2a600"))
    with figures(basename, display) as new:
        for letter in ("A", "B"):
            _abc(new, new_terms, letter, None)
        number = 0
        for letter in ("A", "B") if velocities.size > 1 else ():
            values = _matrix(new_terms, letter)
            for indices, name in (
                (_LONGITUDINAL, "longitudinal"),
                (_LATERAL, "lateral"),
            ):
                number += 1
                figure = new(number, f"{letter} at all speeds, {name}", (13, 10))
                for k, (i, j) in enumerate((i, j) for i in indices for j in indices):
                    title = f"${letter}_{{{i + 1}{j + 1}}}$"
                    roll = letter == "B" and i == j == 3
                    if roll:
                        title = "$B_{44}+B_{44}^*$"
                    axes = panel(
                        figure, 3, 3, k + 1, xlabel="frequency (rad/s)", title=title
                    )
                    for speed, U in enumerate(velocities):
                        curve = values[i, j, :, speed]
                        if roll and "roll" in vessel:  # VERES data only
                            Bv44 = np.asarray(vessel["roll"]["Bv44"], dtype=float)
                            curve = curve + Bv44.reshape(freqs.size, -1)[:, speed]
                        style, color = styles[speed]
                        axes.plot(
                            freqs, curve, style, color=color, label=f"U={U:g} m/s"
                        )
                    legend(axes)
    return new.figures


def draw_rao(
    figure: Figure,
    w: Array,
    amplitude: Array,
    phase: Array,
    headings: Sequence[float],
    kind: str,
    first: int,
    blackWhite: bool = False,
) -> None:
    """One figure of ``plotRAO``: three degrees of freedom, amplitude and phase.

    ``amplitude`` and the unwrapped ``phase`` (rad) have the shape
    (6, frequencies, headings), ``headings`` are in degrees and ``first`` is the
    first degree of freedom, 0 or 3. ``kind`` is ``"Motion"`` or ``"Force"``.
    """
    for row in range(3):
        dof = first + row
        values = amplitude[dof]
        if kind == "Motion":
            unit = "m" if dof < 3 else "deg"
            if dof >= 3:
                values = np.rad2deg(values)
        else:
            unit = "N" if dof < 3 else "Nm"
        name = f"{_DOF[dof]} {kind} RAO"
        for column, (data, title) in enumerate(
            (
                (values, f"{name} - Amplitude ({unit})"),
                (np.rad2deg(phase[dof]), f"{name} - Phase (deg)"),
            )
        ):
            axes = panel(figure, 3, 2, 2 * row + column + 1, title=title)
            axes.set_xlabel("Frequency (rad/s)")
            for i, heading in enumerate(headings):
                style = _STYLES[(i // len(_MARKERS)) % len(_STYLES)]
                axes.plot(
                    w,
                    data[:, i],
                    style,
                    marker=_MARKERS[i % len(_MARKERS)],
                    markersize=3,
                    linewidth=1,
                    color=BLACK if blackWhite else None,
                    label=f"{heading:g} deg",
                )
            if row == 0 and column == 1:
                axes.legend(loc="best", fontsize=8, ncols=2)


def _raos(
    new: Figures,
    vessel: Mapping,
    headings: ArrayLike | None,
    blackWhite: bool,
    numbers: Sequence[int],
) -> None:
    if headings is None or np.size(headings) == 0:
        headings = (0, 30, 60, 90)
    headings = np.ravel(headings).astype(float)
    available = np.rad2deg(np.ravel(vessel["headings"]).astype(float))
    columns = []
    for heading in headings:
        distance = np.abs(np.mod(available - heading + 180, 360) - 180)
        if not distance.min() <= 1e-6:
            raise ValueError(
                f"Heading {heading:g} deg is not available in vessel['headings']"
            )
        columns.append(int(np.argmin(distance)))
    for number in numbers:
        kind = "Motion" if number <= 2 else "Force"
        w, amp, phase = _rao(vessel, f"{kind.lower()}RAO")
        first = 0 if number % 2 else 3
        draw_rao(
            new(number, f"{kind} RAOs, DOFs {first + 1}-{first + 3}", (11, 10)),
            w,
            np.array([values[:, columns] for values in amp]),
            np.array([np.unwrap(values, axis=0)[:, columns] for values in phase]),
            headings,
            kind,
            first,
            blackWhite,
        )


def plotRAO(
    vessel: Mapping,
    headings: ArrayLike | None = None,
    blackWhite: bool = False,
    basename: str | Path | None = None,
    display: bool = True,
) -> dict[int, Figure]:
    """Plot the motion RAOs (figures 1, 2) and the force RAOs (3, 4).

    ``headings`` are in degrees, by default 0, 30, 60 and 90.

    MATLAB documentation
    --------------------
    From ``HYDRO/plotRAO.m``:

    Function for plotting motion and force RAOs. For a list of available MSS
    vessel names with MAT-files containing the structure 'vessel', run

      mssCraft

    Example calls:
      load 'supply' vessel
      plotRAO(vessel)                     % Default: [0 30 60 90], colored lines
      plotRAO(vessel,[0 30 60 90])        % Selected headings, colored lines
      plotRAO(vessel,[0 30 60 90],false)  % Same as the default
      plotRAO(vessel,0:30:180,true)       % Seven headings, black-and-white lines
      plotRAO(vessel,[],true)             % Default headings, black-and-white lines

    headings is a vector in degrees, matched to vessel.headings (radians).
    Requested headings must be present in the dataset; no interpolation is used.
    Omitted or empty headings defaults to [0 30 60 90]. blackWhite is an
    optional logical or 0/1 flag and defaults to false (colored lines).
    Figures 1 and 2 show motion RAOs; figures 3 and 4 show force RAOs.
    An optional four-element cell array specifies target figures. An empty
    cell skips the corresponding plot.
    Each figure has three rows (one per DOF), with amplitude on the left
    and phase on the right. The first speed case is used.

    Original author: Thor I. Fossen
    Date:      2026-10-27
    Revisions:
    """
    with figures(basename, display) as new:
        _raos(new, vessel, headings, blackWhite, (1, 2, 3, 4))
    return new.figures


def plotHydroVesselData(
    vessel: Mapping,
    hasForceRAO: bool | None = None,
    basename: str | Path | None = None,
    display: bool = True,
) -> dict[int, Figure]:
    """Plot all the data that ``vessel`` holds.

    The force RAOs (figures 3, 4), A and B at the first speed (101, 201), the
    damping (50, 51) if ``computeManeuveringModel`` has been run, and the mean
    wave drift (100) if the data has it for every 10 deg. ``hasForceRAO`` is
    found from the vessel when not given.

    MATLAB documentation
    --------------------
    From ``HYDRO/utils/plotHydroVesselData.m``:

    Plot the available hydrodynamic data in figures owned by the setup window.
    """
    if hasForceRAO is None:
        hasForceRAO = "forceRAO" in vessel
    power = vessel.get("powerBased", {})
    headings = np.rad2deg(np.ravel(vessel["headings"]).astype(float))
    drift = vessel.get("drift", {})
    every_10_deg = headings.size == 36 and np.allclose(
        headings, np.arange(0, 360, 10), rtol=0, atol=1e-6
    )
    with figures(basename, display) as new:
        if hasForceRAO:
            # The headings of the data that are nearest to the default ones
            targets = np.array([0, 30, 60, 90])
            distance = np.abs(np.mod(headings[:, None] - targets + 180, 360) - 180)
            nearest = list(dict.fromkeys(np.argmin(distance, axis=0)))
            _raos(new, vessel, headings[nearest], False, (3, 4))
        _abc(new, vessel, "A", 0)
        _abc(new, vessel, "B", 0)
        if "B_eq" in power and "Bv" in power:
            _bv(new, vessel)
        if "w" in drift and "coeff" in drift and every_10_deg:
            _wd(new, vessel, "rads", 0, 100)
    return new.figures
