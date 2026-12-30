"""The figures of the examples draw the same curves as the MATLAB scripts.

``golden/data/example_plot_case.json`` records what each script plots, with long
lines thinned to 101 samples. The examples are called with the same settings as
for ``golden/data/ex_case.json``.
"""

import inspect
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from golden_utils import FakeRng, load
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from numpy.typing import ArrayLike, NDArray

mpl = pytest.importorskip("matplotlib")
mpl.use("Agg")

from matplotlib import pyplot as plt  # noqa: E402
from test_plotting import cell  # noqa: E402

from msspy import demos  # noqa: E402
from msspy.examples import (  # noqa: E402
    analysis,
    control,
    estimation,
    forces,
    hydrostatics,
    maneuvering,
    paths,
    vehicle_control,
    waves,
)

Array = NDArray[np.float64]

RECORDS = load("example_plot_case")
MODULES = (
    analysis,
    control,
    estimation,
    forces,
    hydrostatics,
    maneuvering,
    paths,
    vehicle_control,
    waves,
)

# Examples that draw no figure
NO_FIGURES = {
    "exINS_AHRS",
    "exINS_Euler",
    "exINS_MEKF",
    "exAUVHydrostatics",
    "exBoxShapedShip",
    "exShipHydrostatics",
    "exQuest",
    "exLQR",
    "exLQtrack",
    "exObsCtr",
    "exRegularWaveEstimation",
}


def wave_force(args: Sequence[Any]) -> Callable[[], dict]:
    return lambda: waves.exWaveForceRAO(*args, rng=FakeRng())


SUPPLY = ("supply.mat", "JONSWAP", False, 3, 0.8, np.deg2rad(140), 20)
SPHEROID = ("AUV_FUNCTION", "Modified PM", True, 1, 1.2, np.pi / 6, 5)

# Each record with the plot function and the call that gives its data
CASES = {
    "exEKF_1": ("exEKF", lambda: estimation.exEKF(rng=FakeRng())),
    "exEKFparameterEstimation_1": (
        "exEKFparameterEstimation",
        lambda: estimation.exEKFparameterEstimation(rng=FakeRng()),
    ),
    "exFeedback_1": ("exFeedback", lambda: control.exFeedback(rng=FakeRng())),
    "exKF_1": ("exKF", lambda: estimation.exKF(rng=FakeRng())),
    "exIntWindup_1": ("exIntWindup", lambda: control.exIntWindup(rng=FakeRng())),
    "exINSwaveFilter_1": (
        "exINSwaveFilter",
        lambda: estimation.exINSwaveFilter(rng=FakeRng()),
    ),
    "exWaveFreqObserver_1": (
        "exWaveFreqObserver",
        lambda: estimation.exWaveFreqObserver(rng=FakeRng()),
    ),
    "exKalmanWavefilterAutopilot_1": (
        "exKalmanWavefilterAutopilot",
        lambda: estimation.exKalmanWavefilterAutopilot(rng=FakeRng()),
    ),
    "exPassiveWavefilterAutopilot_1": (
        "exPassiveWavefilterAutopilot",
        lambda: estimation.exPassiveWavefilterAutopilot(1, rng=FakeRng()),
    ),
    "exPassiveWavefilterAutopilot_2": (
        "exPassiveWavefilterAutopilot",
        lambda: estimation.exPassiveWavefilterAutopilot(2, rng=FakeRng()),
    ),
    "exPassiveWavefilterDP_1": (
        "exPassiveWavefilterDP",
        lambda: estimation.exPassiveWavefilterDP(200, rng=FakeRng()),
    ),
    "exPassiveObs_1": ("exPassiveObs", estimation.exPassiveObs),
    "exOtterEKF_1": ("exOtterEKF", lambda: estimation.exOtterEKF(15)),
    "exLQFinHor_1": ("exLQFinHor", control.exLQFinHor),
    "exQuadProg_1": ("exQuadProg", control.exQuadProg),
    "exRefMod_1": ("exRefMod", control.exRefMod),
    "exSMC_1": ("exSMC", lambda: control.exSMC(N=2400)),
    "exSTA_1": ("exSTA", lambda: control.exSTA(N=12000)),
    "exKT_1": ("exKT", control.exKT),
    "exFFT_1": ("exFFT", lambda: analysis.exFFT(5000, rng=FakeRng())),
    "exLinspec_1": ("exLinspec", analysis.exLinspec),
    "exMDS_1": ("exMDS", analysis.exMDS),
    "exMSI_1": ("exMSI", analysis.exMSI),
    "exNomoto_1": ("exNomoto", analysis.exNomoto),
    "exResonance_1": ("exResonance", analysis.exResonance),
    "exLoadCondition_1": ("exLoadCondition", hydrostatics.exLoadCondition),
    "exPlotGM_1": ("exPlotGM", hydrostatics.exPlotGM),
    "exWindForce_1": ("exWindForce", forces.exWindForce),
    "exWageningen_1": ("exWageningen", forces.exWageningen),
    "exHermiteWaypoints_1": (
        "exHermiteWaypoints",
        lambda: paths.exHermiteWaypoints(plotStep=100),
    ),
    "exHybridPath_1": ("exHybridPath", paths.exHybridPath),
    "exPathGen_1": ("exPathGen", paths.exPathGen),
    "exSpline_1": ("exSpline", paths.exSpline),
    "exPlotRAO_1": ("exPlotRAO", waves.exPlotRAO),
    "exWaveForceRAO_1": ("exWaveForceRAO", wave_force(SUPPLY)),
    "exWaveForceRAO_2": ("exWaveForceRAO", wave_force(SPHEROID)),
    "exWaveMotionRAO_1": (
        "exWaveMotionRAO",
        lambda: waves.exWaveMotionRAO(T_final=20, rng=FakeRng()),
    ),
    "exPullout_1": ("exPullout", maneuvering.exPullout),
    "exTurnCircle_1": ("exTurnCircle", maneuvering.exTurnCircle),
    "exZigZag_1": ("exZigZag", lambda: maneuvering.exZigZag(300, 40)),
    "exRRD2_1": ("exRRD2", lambda: maneuvering.exRRD2(rng=FakeRng())),
    "exRRD3_1": ("exRRD3", maneuvering.exRRD3),
    "exManeuveringModel_1": (
        "exManeuveringModel",
        lambda: maneuvering.exManeuveringModel(60, rng=FakeRng),
    ),
    "exMovingMass_1": ("exMovingMass", vehicle_control.exMovingMass),
    "exUSVgyrostab_1": (
        "exUSVgyrostab",
        lambda: vehicle_control.exUSVgyrostab(4, 2, rng=FakeRng()),
    ),
    "exWOPC_1": ("exWOPC", lambda: vehicle_control.exWOPC(0, 60)),
    "exWOPC_2": ("exWOPC", lambda: vehicle_control.exWOPC(1, 60)),
    "KinDemo_1": ("KinDemo", demos.KinDemo),
    "StabDemo_1": ("StabDemo", lambda: demos.StabDemo(1)),
    "StabDemo_2": ("StabDemo", lambda: demos.StabDemo(3)),
    "StabDemo_3": ("StabDemo", lambda: demos.StabDemo(4)),
    "WaveDemo_1": ("WaveDemo", demos.WaveDemo),
}


# The plot function of each example and demo, beside it in its module
PLOTS = {
    name: function
    for module in (*MODULES, demos)
    for name, function in inspect.getmembers(module, inspect.isfunction)
    if name.startswith("plot") and function.__module__ == module.__name__
}


def plot_function(name: str) -> Callable[..., dict[int, Figure]]:
    return PLOTS["plot" + name[0].upper() + name[1:]]


@pytest.fixture(scope="module")
def data() -> Callable[[str], dict]:
    """Run each example once for all tests of this module."""
    results = {}

    def run(case: str) -> dict:
        if case not in results:
            results[case] = CASES[case][1]()
        return results[case]

    return run


def listed(value: dict | list) -> list:
    """``jsonencode`` writes a single struct without the list around it."""
    return [value] if isinstance(value, dict) else value


def thinned(values: ArrayLike) -> Array:
    """The samples that the recording keeps of a long line."""
    values = np.asarray(values, dtype=float)
    n = values.size
    if n <= 101:
        return values
    return values[(np.arange(101) * (n - 1) + 50) // 100]


def is_level(axes: Axes, line: Line2D) -> bool:
    """True for a line of ``axhline``, which spans the axes at one value."""
    return line.get_transform() == axes.get_yaxis_transform()


def same(a: Sequence[Array], b: Sequence[Array]) -> bool:
    return all(
        u.size == v.size and np.allclose(u, v, rtol=1e-6, atol=1e-8, equal_nan=True)
        for u, v in zip(a, b, strict=True)
    )


def unique(lines: list) -> list:
    """Lines without repeats: MATLAB draws some waypoints many times."""
    found = []
    for line in lines:
        if not any(same(line, other) for other in found):
            found.append(line)
    return found


def expected_lines(case: str) -> dict:
    lines = {}
    for line in listed(RECORDS[case]["lines"]):
        key = (line["figure"], tuple(round(v, 6) for v in line["cell"]))
        values = [np.atleast_1d(np.asarray(v, dtype=float)) for v in line["data"]]
        # exPathGen starts some panels with plot(0, 0)
        if case.startswith("exPathGen") and values[0].size == 1 and not values[1][0]:
            continue
        if case.startswith("exLinspec"):
            # waveSpectrum moves w = 0 to 1e-4 in its own copy, to divide by it
            values[0][values[0] == 1e-4] = 0
        lines.setdefault(key, []).append(values)
    return lines


def drawn_lines(case: str, figures: dict[int, Figure]) -> dict:
    lines = {}
    for number, figure in figures.items():
        for axes in figure.axes:
            for line in axes.lines:
                if not is_level(axes, line):
                    values = [
                        thinned(line.get_xdata()),
                        thinned(line.get_ydata()),
                    ]
                    lines.setdefault((number, cell(axes)), []).append(values)
    if case.startswith("exLinspec"):
        # The clf in MATLAB's waveSpectrum leaves only the last of the three
        # panels, which then fills the figure.
        last = lines[1, (round(2 / 3, 6), 0, 1, 1)]
        lines = {(1, (0, 0, 1, 1)): last}
    if case.startswith("exHybridPath"):  # MATLAB draws one waypoint at a time
        waypoints, *others = lines[1, (0, 0, 1, 1)]
        points = [list(point) for point in np.transpose(waypoints)[..., None]]
        lines[1, (0, 0, 1, 1)] = points + others
    return lines


def test_every_example_with_figures_has_a_plot_function() -> None:
    examples = {
        name
        for module in (*MODULES, demos)
        for name, function in inspect.getmembers(module, inspect.isfunction)
        if function.__module__ == module.__name__
        and (name.startswith("ex") or name.endswith("Demo"))
        and not name.startswith("plot")
    }
    plotted = {name for name, _ in CASES.values()}
    plotted |= {"exRRD1"}  # needs a toolbox to record, see below
    assert {plot_function(name).__name__ for name in plotted} == set(PLOTS)
    # ManDemo only runs other examples
    assert examples - plotted == NO_FIGURES | {"ManDemo"}
    assert set(CASES) == set(RECORDS)


@pytest.mark.parametrize("case", CASES)
def test_lines_match_matlab(case: str, data: Callable[[str], dict]) -> None:
    record = RECORDS[case]
    figures = plot_function(CASES[case][0])(data(case), display=False)
    expected, actual = expected_lines(case), drawn_lines(case, figures)

    assert sorted(actual) == sorted(expected)
    for key, wanted in expected.items():
        found = unique(actual[key])
        wanted = unique(wanted)
        assert len(found) == len(wanted), f"number of lines in {key}"
        for values in wanted:
            match = next(
                (i for i, other in enumerate(found) if same(values, other)), None
            )
            assert match is not None, f"a MATLAB line is missing in {key}"
            del found[match]

    for level in listed(record["hlines"]):
        axes = next(
            a
            for a in figures[level["figure"]].axes
            if cell(a) == tuple(round(v, 6) for v in level["cell"])
        )
        heights = [line.get_ydata()[0] for line in axes.lines if is_level(axes, line)]
        assert level["y"] in heights


# The panels with a vertical position or velocity (w, too), positive downwards
DOWNWARDS = {
    "exOtterEKF": {(2, "Heave velocity (m/s)"), (2, "Down position (m)")},
    "exWaveMotionRAO": {(2, "z-position (m)"), (3, "Heave velocity (m/s)")},
    "exManeuveringModel": {
        (number, "Vertical (heave) position (m)") for number in (1, 2, 3)
    },
}


@pytest.mark.parametrize("case", CASES)
def test_down_axes_point_downwards(case: str, data: Callable[[str], dict]) -> None:
    name = CASES[case][0]
    figures = plot_function(name)(data(case), display=False)
    inverted = {
        (number, axes.get_title() or axes.lines[0].get_label())
        for number, figure in figures.items()
        for axes in figure.axes
        if axes.yaxis_inverted()
    }
    assert inverted == DOWNWARDS.get(name, set())


def test_exRRD1_draws_the_gain_and_phase_of_its_models() -> None:
    """MATLAB plots these with ``bode``, which the reference runs do not have."""
    result = maneuvering.exRRD1()
    figures = maneuvering.plotExRRD1(result, display=False)
    gain, phase = figures[1].axes
    models = ("yaw", "red_yaw", "roll", "red_roll")
    for name, line, angle in zip(models, gain.lines, phase.lines, strict=True):
        np.testing.assert_allclose(line.get_xdata(), result["w"])
        np.testing.assert_allclose(line.get_ydata(), 20 * np.log10(result[name]["mag"]))
        shift = -180 if name == "roll" else 0
        np.testing.assert_allclose(
            angle.get_ydata(), np.rad2deg(result[name]["phase"]) + shift
        )


def test_saving_and_showing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, data: Callable[[str], dict]
) -> None:
    shown = []
    monkeypatch.setattr(plt, "show", lambda: shown.append(len(plt.get_fignums())))
    plt.close("all")
    basename = tmp_path / "new folder" / "msi"
    figures = analysis.plotExMSI(data("exMSI_1"), basename=basename)
    assert list(figures) == [1, 2] and shown == [2]
    width, height = figures[2].get_size_inches()
    image = plt.imread(basename.parent / "msi_fig2.png")
    assert image.shape[:2] == (round(height * 300), round(width * 300))
    plt.close("all")
