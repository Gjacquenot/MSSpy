"""The plot functions draw what the plot code of the MSS ``SIM*.m`` scripts draws.

``golden/generate_plots.m`` runs the plotting part of each script on made-up
data and records every line. The same data is built here, and the lines of the
Matplotlib figures are compared figure by figure and panel by panel.
"""

import inspect
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import matplotlib
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from numpy.typing import NDArray

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest
from golden_utils import load

from msspy.craft import (
    auv_sim,
    hydrovessel_sim,
    rov_sim,
    ship_sim,
    snake_sim,
    uav_sim,
    usv_sim,
)
from msspy.gnc.guidance import Waypoints
from msspy.ins import sim as ins_sim

Array = NDArray[np.float64]

RECORDS = load("plot_case")

N, M = 7, 4
t = np.arange(N) * 0.5
wpt = Waypoints(x=[0, 10, 25], y=[0, 5, -5], z=[0, 3, 8])


def syn(rows: int, columns: int, seed: int) -> Array:
    """The numbers of ``syn`` in generate_plots.m."""
    i = np.arange(1, rows + 1)[:, None]
    k = np.arange(1, columns + 1)
    return np.sin(i * 0.7 + k * 1.3 + seed) * 0.5 + k * 0.01


def vector(rows: int, seed: int) -> Array:
    return syn(rows, 1, seed)[:, 0]


def unit_rows(q: Array) -> Array:
    return q / np.linalg.norm(q, axis=1, keepdims=True)


def fields(table: Array, **widths: Any) -> dict:
    """Split the columns of a MATLAB table into the fields of the port."""
    data, start = {}, 0
    for name, width in widths.items():
        data[name] = table[:, start : start + width]
        if width == 1:
            data[name] = data[name][:, 0]
        start += width
    assert start == table.shape[1]
    return data


def nomoto() -> dict:
    names = ("psi", "r", "delta", "delta_c", "psi_d", "r_d")
    return {"time": t} | fields(syn(N, 6, 1), **dict.fromkeys(names, 1))


def mariner(ControlFlag: int) -> dict:
    names = ("psi_d", "r_d", "chi_d", "omega_chi_d", "delta_c", "U_hat")
    names += ("chi_hat", "omega_chi_hat")
    return {
        "time": t,
        "ControlFlag": ControlFlag,
        "wayPoints": np.column_stack((wpt.x, wpt.y)),
        "R_switch": 4,
        "U0": 7.7175,
    } | fields(syn(N, 15, 1), x=7, **dict.fromkeys(names, 1))


def clarke83() -> dict:
    long_t = np.arange(450) * 0.5
    return {"time": long_t} | fields(syn(450, 6, 1), eta=3, nu=3)


def osv() -> dict:
    data = fields(syn(N, 18, 1), eta=6, nu=6, ui=6)
    data.update(
        time=t,
        eta_total=data["eta"] + syn(N, 6, 2),
        nu_total=data["nu"] + syn(N, 6, 3),
        n_max=np.array([140, 141, 200, 201]),
        az_max=np.pi / 3,
    )
    return data


def npsauv(ControlFlag: int) -> dict:
    names = {"z_d": 1, "theta_d": 1, "psi_d": 1, "r_d": 1, "u_com": 5, "x": 17}
    names |= {"Vc": 1, "betaVc": 1, "vD_c": 1}
    return {
        "time": t,
        "alos": syn(N, 4, 2),
        "current": syn(N, 3, 3),
        "wpt": wpt,
        "ControlFlag": ControlFlag,
    } | fields(syn(N, 29, 1), **names)


def remus100(ControlFlag: int, KinematicsFlag: int, waves: bool) -> dict:
    x = syn(N, 12 if KinematicsFlag == 1 else 13, 4)
    if KinematicsFlag == 2:
        x[:, 9:13] = unit_rows(x[:, 9:13])
    names = dict.fromkeys(("z_d", "theta_d", "psi_d", "r_d", "Vc"), 1)
    names |= {"betaVc": 1, "vD_c": 1, "ui": 3}
    data = {
        "time": t,
        "x": x,
        "alos": syn(N, 4, 2),
        "current": syn(N, 3, 3),
        "wpt": wpt,
        "ControlFlag": ControlFlag,
        "KinematicsFlag": KinematicsFlag,
        "Hs": 1.2,
        "w0": 1.5,
    } | fields(syn(N, 10, 1), **names)
    if waves:
        data |= fields(syn(N, 13, 5), tau_wave1=6, tau_wave2=6, waveElevation=1)
    return data


def environment(spreadingFlag: bool = True) -> dict:
    return {
        "Hs": 1.2,
        "w0": 1.5,
        "beta_wave": 2.4,
        "spectrumType": "JONSWAP",
        "spreadingFlag": spreadingFlag,
        "Omega": np.linspace(0.5, 3, N),
        "mu": np.linspace(-np.pi / 2, np.pi / 2, 8),
        "S_M": syn(N, 8, 6),
    }


def lauvMarie(ControlFlag: int, spreadingFlag: bool) -> dict:
    names = {"z_d": 1, "theta_d": 1, "psi_d": 1, "r_d": 1, "tau": 6, "x": 12}
    names |= {"Vc": 1, "betaVc": 1, "vD_c": 1, "tau_wave1": 6, "tau_wave2": 6}
    names |= {"waveElevation": 1}
    return {
        "time": t,
        "alos": syn(N, 4, 2),
        "current": syn(N, 3, 3),
        "wpt": wpt,
        "ControlFlag": ControlFlag,
        "environment": environment(spreadingFlag),
    } | fields(syn(N, 38, 1), **names)


def blueROV2(n: int) -> dict:
    names = {"z_ref": 1, "z_d": 1, "psi_d": 1, "y_e": 1, "x": 12, "tau_cmd": 6}
    names |= {"tau_wave1": 6, "tau_wave2": 6, "rpm_cmd": n, "rpm": n}
    return {"time": t, "wpt": wpt} | fields(syn(N, 34 + 2 * n, 1), **names)


def otter(ControlFlag: int, waves: bool, spreadingFlag: bool) -> dict:
    names = {"x": 12, "r_d": 1, "psi_d": 1, "tau_wave1": 6, "tau_wave2": 6}
    path = SimpleNamespace(x_path=vector(9, 2), y_path=vector(9, 3))
    data = {
        "time": t,
        "ControlFlag": ControlFlag,
        "wpt": wpt,
        "R_switch": 4,
        "path": path,
    } | fields(syn(N, 27, 1), **names, waveElevation=1)
    if waves:
        data["environment"] = environment(spreadingFlag)
    return data


def surveyUSV() -> dict:
    def run(seed: int) -> dict:
        names = {"nu": 6, "eta": 6, "gimbal": 2, "tau_cmd": 1, "tau_p": 1}
        names |= {"tau_dp": 6, "tau_wave1": 6, "waveElevation": 1}
        return fields(syn(N, 29, seed), **names)

    return {"time": t, "off": run(1), "on": run(2)}


def skywalkerX8() -> dict:
    return {
        "time": t,
        "state": syn(N, 14, 1),
        "course": vector(N, 2),
        "courseReference": vector(N, 3),
        "courseCommand": vector(N, 4),
        "euler": syn(N, 3, 5),
        "crossTrackError": vector(N, 6),
        "airspeed": vector(N, 7),
        "altitudeReference": 100,
        "airspeedReference": 18,
        "waypointsNE": np.column_stack((wpt.x, wpt.y)),
    }


def eelume() -> dict:
    state = syn(N, 29, 1)
    state[:, 17:21] = unit_rows(state[:, 17:21])  # the base quaternion
    return {
        "time": t,
        "state": state,
        "positionReference": syn(N, 3, 2),
        "quaternionReference": unit_rows(syn(N, 4, 3)),
        "jointReference": syn(N, 8, 4),
    }


def hydroVessel() -> dict:
    names = {"eta": 6, "nu": 6, "tau": 6, "tau_wave1": 6, "tau_wave2": 6}
    data = fields(syn(N, 31, 1), **names, waveElevation=1)
    return data | {"time": t, "environment": environment()}


posdata = np.column_stack((syn(M, 1, 7), syn(M, 3, 8)))


def aidedINSheave() -> dict:
    return {
        "t": t,
        "t_m": posdata[:, 0],
        "y_m": posdata[:, 1],
        "f_s": 1000,
        "f_pos": 10,
    } | fields(syn(N, 6, 1), x=3, x_hat=3)


def aidedINSeuler(method: str) -> dict:
    return {
        "t": t,
        "x": syn(N, 15, 1),
        "x_hat": syn(N, 9, 2),
        "theta_hat": syn(N, 3, 3),
        "b_ars_hat": syn(N, 3, 4),
        "position": posdata,
        "attitudeMethod": method,
        "f_fast": 1000,
        "f_slow": 5,
    }


def aidedINSquat() -> dict:
    x_ins = syn(N, 16, 2)
    x_ins[:, 9:13] = unit_rows(x_ins[:, 9:13])
    return {
        "t": t,
        "x": syn(N, 15, 1),
        "x_ins": x_ins,
        "position": posdata,
        "f_fast": 1000,
        "f_slow": 5,
    }


def attitude() -> dict:
    return {
        "t": t,
        "euler": syn(N, 3, 1),
        "b_ars": syn(N, 6, 1)[:, 3:],
        "quat_est": unit_rows(syn(N, 4, 2)),
        "b_ars_est": syn(N, 3, 3),
    }


# Name of the record: the simulation and the data of the port
CASES = {
    "clarke83": ("clarke83", clarke83),
    "container": (
        "container",
        lambda: {"time": t, "x1": syn(N, 10, 1), "x2": syn(N, 9, 2)},
    ),
    "frigate": ("frigate", nomoto),
    "zeefakkel": ("zeefakkel", nomoto),
    "mariner_1": ("mariner", lambda: mariner(1)),
    "mariner_2": ("mariner", lambda: mariner(2)),
    "navalvessel": (
        "navalvessel",
        lambda: (
            {"time": t} | fields(syn(N, 11, 1), x=6, tauN=1, U=1, position=2, psi_d=1)
        ),
    ),
    "northernClipper": (
        "northernClipper",
        lambda: (
            {
                "time": t,
                "psi_ref": 0.9,
                "n_max": np.array([250, 250, 250, 250, 160, 160]),
            }
            | fields(syn(N, 18, 1), nu=3, eta=3, n=6, n_c=6)
        ),
    ),
    "tanker": (
        "tanker",
        lambda: (
            {"time": t} | fields(syn(N, 12, 1), x=8, U=1, psi_ref=1, delta_c=1, n_c=1)
        ),
    ),
    "semisub": (
        "semisub",
        lambda: {"time": t, "psi_d": 0.17} | fields(syn(N, 12, 1), eta=6, nu=6),
    ),
    "osv": ("osv", osv),
    "dsrv": (
        "dsrv",
        lambda: {"time": t} | fields(syn(N, 8, 1), x=5, delta_s=1, theta_d=1, z_d=1),
    ),
    "npsauv_1": ("npsauv", lambda: npsauv(1)),
    "npsauv_2": ("npsauv", lambda: npsauv(2)),
    "remus100_1": ("remus100", lambda: remus100(4, 2, True)),
    "remus100_2": ("remus100", lambda: remus100(1, 1, False)),
    "remus100_3": ("remus100", lambda: remus100(3, 2, False)),
    "lauvMarie_1": ("lauvMarie", lambda: lauvMarie(1, False)),
    "lauvMarie_2": ("lauvMarie", lambda: lauvMarie(2, True)),
    "blueROV2": ("blueROV2", lambda: blueROV2(6)),
    "blueROV2Heavy": ("blueROV2Heavy", lambda: blueROV2(8)),
    "otter_1": ("otter", lambda: otter(1, True, True)),
    "otter_2": ("otter", lambda: otter(2, True, False)),
    "otter_3": ("otter", lambda: otter(3, False, False)),
    "otter_4": ("otter", lambda: otter(4, False, False)),
    "surveyUSV": ("surveyUSV", surveyUSV),
    "skywalkerX8": ("skywalkerX8", skywalkerX8),
    "eelume": ("eelume", eelume),
    "hydroVessel": ("hydroVessel", hydroVessel),
    "aidedINSheave": ("aidedINSheave", aidedINSheave),
    "aidedINSeuler_compass": ("aidedINSeuler", lambda: aidedINSeuler("compass")),
    "aidedINSeuler_ahrs": ("aidedINSeuler", lambda: aidedINSeuler("ahrs")),
    "aidedINSquat": ("aidedINSquat", aidedINSquat),
    "quatMEKF": ("quatMEKF", attitude),
    "quatObserver": ("quatObserver", attitude),
}


def cell(axes: Axes) -> tuple[float, float, float, float]:
    """The panel as fractions [top, left, bottom, right] of the figure."""
    spec = axes.get_subplotspec()
    rows, columns = spec.get_gridspec().get_geometry()
    return (
        round(spec.rowspan.start / rows, 6),
        round(spec.colspan.start / columns, 6),
        round(spec.rowspan.stop / rows, 6),
        round(spec.colspan.stop / columns, 6),
    )


def drawn_lines(figures: dict[int, Figure]) -> dict:
    """Map ``(figure, panel)`` to the data of its lines."""
    lines = {}
    for number, figure in figures.items():
        for axes in figure.axes:
            for line in axes.lines:
                if hasattr(line, "get_data_3d"):
                    data = line.get_data_3d()
                else:
                    data = (line.get_xdata(), line.get_ydata())
                lines.setdefault((number, cell(axes)), []).append(
                    [np.asarray(values, dtype=float) for values in data]
                )
    return lines


def same(a: Sequence[Array], b: Sequence[Array]) -> bool:
    return len(a) == len(b) and all(
        np.size(u) == np.size(v) and np.allclose(u, v, rtol=1e-9, atol=1e-9)
        for u, v in zip(a, b, strict=True)
    )


# The plot function of each simulation, beside it in its module
MODULES = (
    auv_sim,
    hydrovessel_sim,
    rov_sim,
    ship_sim,
    snake_sim,
    uav_sim,
    usv_sim,
    ins_sim,
)
PLOTS = {
    name: function
    for module in MODULES
    for name, function in inspect.getmembers(module, inspect.isfunction)
    if name.startswith("plotSIM") and function.__module__ == module.__name__
}


def test_every_plot_function_is_compared() -> None:
    compared = {"plotSIM" + name for name, _ in CASES.values()}
    assert compared == set(PLOTS)
    assert set(CASES) == set(RECORDS)


@pytest.mark.parametrize("case", CASES)
def test_lines_match_matlab(case: str) -> None:
    name, build = CASES[case]
    record = RECORDS[case]
    figures = PLOTS["plotSIM" + name](build(), display=False)

    expected = {}
    for line in record["lines"]:
        key = (line["figure"], tuple(round(v, 6) for v in line["cell"]))
        data = [np.atleast_1d(np.asarray(v, dtype=float)) for v in line["data"]]
        expected.setdefault(key, []).append(data)
    actual = drawn_lines(figures)

    assert sorted(actual) == sorted(expected)
    for key, wanted in expected.items():
        found = list(actual[key])
        assert len(found) == len(wanted), f"number of lines in {key}"
        for data in wanted:
            match = next(
                (i for i, other in enumerate(found) if same(data, other)), None
            )
            assert match is not None, f"a MATLAB line is missing in {key}"
            del found[match]

    reversed_axes = record["reversed"]
    if isinstance(reversed_axes, dict):  # jsonencode of a single struct
        reversed_axes = [reversed_axes]
    for item in reversed_axes:
        where = tuple(round(v, 6) for v in item["cell"])
        axes = next(a for a in figures[item["figure"]].axes if cell(a) == where)
        assert getattr(axes, f"{item['axis']}axis_inverted")()


# The panels with a vertical position or velocity (w, too), positive downwards
DOWN_EAST = (6, "Down-East plot (m)")  # only drawn with path following
AUV_W = {(1, "Heave velocity (m/s)"), (4, "Vehicle heave velocity (m/s)")}
ROV = {(1, "Depth (m)"), (3, "Heave w (m/s)")}
DOWNWARDS = {
    "dsrv": {(2, "Depth z (m)"), (2, "Heave velocity (m/s)")},
    "npsauv": {(2, "Down position (m)"), DOWN_EAST} | AUV_W,
    "remus100": {(2, "Heave position (m)"), DOWN_EAST} | AUV_W,
    "lauvMarie": {(2, "Down position (m)"), DOWN_EAST} | AUV_W,
    "blueROV2": ROV,
    "blueROV2Heavy": ROV,
    "eelume": {(1, "Heave (m/s)"), (3, "Down (m)")},
    "otter": {(2, "Heave velocity (m/s)"), (3, "Heave position (m)")},
    "osv": {(2, "CO heave (m)"), (3, "Heave w (m/s)")},
    "hydroVessel": {(1, "Down position (m)")},
    "aidedINSheave": {(1, "Down position [m]"), (1, "Down velocity [m/s]")},
}


@pytest.mark.parametrize("case", CASES)
def test_down_axes_point_downwards(case: str) -> None:
    name, build = CASES[case]
    figures = PLOTS["plotSIM" + name](build(), display=False)
    inverted = {
        (number, axes.get_title() or axes.get_ylabel() or axes.lines[0].get_label())
        for number, figure in figures.items()
        for axes in figure.axes
        if not hasattr(axes, "zaxis") and axes.yaxis_inverted()
    }
    expected = DOWNWARDS.get(name, set())
    assert inverted == {
        (number, title) for number, title in expected if number in figures
    }
    for figure in figures.values():
        for axes in figure.axes:
            if hasattr(axes, "zaxis") and "Down" in axes.get_zlabel():
                assert axes.zaxis_inverted()


def test_saving_at_300_dpi(tmp_path: Path) -> None:
    data = nomoto()
    basename = tmp_path / "new folder" / "frigate"
    figures = ship_sim.plotSIMfrigate(data, basename=basename, display=False)
    assert list(figures) == [1]
    png = basename.parent / "frigate_fig1.png"
    width, height = figures[1].get_size_inches()
    image = plt.imread(png)
    assert image.shape[:2] == (round(height * 300), round(width * 300))


def test_display_shows_the_figures(monkeypatch: pytest.MonkeyPatch) -> None:
    shown = []
    monkeypatch.setattr(plt, "show", lambda: shown.append(plt.get_fignums()))
    plt.close("all")
    ship_sim.plotSIMfrigate(nomoto())
    assert len(shown) == 1 and len(shown[0]) == 1
    plt.close("all")

    ship_sim.plotSIMfrigate(nomoto(), display=False)
    assert len(shown) == 1 and plt.get_fignums() == []


@pytest.mark.parametrize(
    "name, options",
    [
        ("frigate", {"T_final": 1}),
        ("mariner", {"T_final": 1, "ControlFlag": 2}),
        ("northernClipper", {"T_final": 1}),
        ("semisub", {"T_final": 1}),
        ("osv", {"T_final": 1}),
        ("npsauv", {"T_final": 1, "ControlFlag": 2}),
        ("remus100", {"T_final": 1}),
        ("lauvMarie", {"T_final": 1, "ControlFlag": 2}),
        ("blueROV2Heavy", {"T_final": 1}),
        ("otter", {"T_final": 1, "ControlFlag": 4, "wavesEnabled": True}),
        ("aidedINSheave", {"T_final": 0.5}),
        ("aidedINSeuler", {"T_final": 0.5}),
        ("aidedINSquat", {"T_final": 0.5}),
    ],
)
def test_output_of_the_simulation_can_be_plotted(name: str, options: dict) -> None:
    """The simulations return every field that their figures need."""
    function = next(
        getattr(module, "SIM" + name)
        for module in MODULES
        if hasattr(module, "SIM" + name)
    )
    figures = PLOTS["plotSIM" + name](function(**options), display=False)
    assert figures


WITHOUT_MATPLOTLIB = """
import sys

sys.modules["matplotlib"] = None  # as if it were not installed
from msspy import __main__ as cli

cli.programs()  # imports every module with a program and its plot function
from msspy.craft.ship_sim import SIMfrigate, plotSIMfrigate

data = SIMfrigate(T_final=1)
try:
    plotSIMfrigate(data)
except ImportError as error:
    print(error)
"""


def test_matplotlib_is_only_needed_to_draw() -> None:
    run = subprocess.run(
        [sys.executable, "-c", WITHOUT_MATPLOTLIB],
        capture_output=True,
        text=True,
        check=True,
    )
    assert run.stdout == "Plotting needs Matplotlib: pip install matplotlib\n"
