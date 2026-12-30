"""The plots of the hydrodynamic data."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from msspy.hydro.maneuvering import computeManeuveringModel
from msspy.hydro.plots import (
    plot_speedterms,
    plotAB_eq,
    plotABC,
    plotAterms,
    plotBv,
    plotHydroVesselData,
    plotRAO,
    plotTF,
    plotWD,
)
from msspy.hydro.vessels import loadVessel

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")


@pytest.fixture(scope="module")
def raw() -> dict:
    return loadVessel("supply.mat")


@pytest.fixture(scope="module")
def vessel(raw: dict) -> dict:
    return computeManeuveringModel(raw)


def lines(axes: Any) -> list:
    return [line.get_ydata() for line in axes.get_lines()]


@pytest.mark.parametrize(
    ("kind", "first", "scale", "roll_scale"),
    [("motion", 70, 1, 180 / np.pi), ("force", 80, 1e-3, 1e-3)],
)
def test_transfer_functions(
    raw: dict, kind: str, first: int, scale: float, roll_scale: float
) -> None:
    out = plotTF(raw, kind, "rads", display=False)
    assert list(out) == list(range(first, first + 6))
    amp = raw[f"{kind}RAO"]["amp"]
    surge, phase = out[first].axes
    assert len(surge.get_lines()) == 7  # 0, 30, ..., 180 deg
    np.testing.assert_allclose(lines(surge)[3], scale * amp[0][:, 9])
    np.testing.assert_allclose(
        lines(out[first + 3].axes[0])[1], roll_scale * amp[3][:, 3]
    )
    unwrapped = np.unwrap(raw[f"{kind}RAO"]["phase"][0], axis=0)
    np.testing.assert_allclose(lines(phase)[0], np.rad2deg(unwrapped[:, 0]))


@pytest.mark.parametrize(
    ("x_axis", "factor"),
    [("s", lambda w: 2 * np.pi / w), ("hz", lambda w: w / (2 * np.pi))],
)
def test_the_frequency_axis(raw: dict, x_axis: str, factor: Any) -> None:
    out = plotWD(raw, x_axis, display=False)
    x = out[100].axes[0].get_lines()[0].get_xdata()
    np.testing.assert_allclose(x, factor(np.ravel(raw["drift"]["w"])))


def test_wave_drift_in_kilonewtons(raw: dict) -> None:
    out = plotWD(raw, targetFigure=7, display=False)
    _, sway, yaw = out[7].axes
    np.testing.assert_allclose(lines(sway)[2], raw["drift"]["coeff"][1][:, 6] / 1000)
    assert yaw.get_ylabel() == "kNm/m^2"


def test_power_based_damping(vessel: dict) -> None:
    out = plotBv(vessel, display=False)
    assert list(out) == [50, 51]
    surge = out[50].axes[0]
    assert len(surge.get_lines()) == 5  # B, B(inf), B_eq, B_v and their sum
    power = vessel["powerBased"]
    np.testing.assert_allclose(lines(surge)[4], power["B_eq"][0, 0] + power["Bv"][0, 0])
    np.testing.assert_allclose(lines(surge)[1], vessel["B"][0, 0, -1])  # at 10 rad/s


@pytest.mark.parametrize(("matrix", "number"), [("A", 101), ("b", 201), ("C", 301)])
def test_the_matrices(raw: dict, matrix: str, number: int) -> None:
    out = plotABC(raw, matrix, display=False)
    assert list(out) == [number]
    longitudinal, lateral = out[number].subfigs
    assert len(longitudinal.axes) == len(lateral.axes) == 9
    # the lateral block starts with element 22
    np.testing.assert_allclose(
        lines(lateral.axes[0])[0], raw[matrix.upper()][1, 1, :-1]
    )


@pytest.mark.parametrize(("matrix", "number"), [("A", 100), ("B", 200)])
def test_the_equivalent_values(vessel: dict, matrix: str, number: int) -> None:
    out = plotAB_eq(vessel, matrix, display=False)
    assert list(out) == [number, number + 1]
    data, equivalent = out[number].axes[1].get_lines()  # element 13
    np.testing.assert_allclose(data.get_ydata(), vessel[matrix][0, 2])
    np.testing.assert_allclose(
        equivalent.get_ydata(), vessel["powerBased"][f"{matrix}_eq"][0, 2]
    )
    np.testing.assert_allclose(equivalent.get_xdata(), vessel["powerBased"]["omega_p"])


def test_raos_at_chosen_headings(raw: dict) -> None:
    out = plotRAO(raw, [0, 90, 180], True, display=False)
    assert list(out) == [1, 2, 3, 4]
    surge = out[3].axes[0]
    assert [line.get_label() for line in surge.get_lines()] == [
        "0 deg",
        "90 deg",
        "180 deg",
    ]
    assert {line.get_color() for line in surge.get_lines()} == {"#191919"}
    np.testing.assert_allclose(lines(surge)[1], raw["forceRAO"]["amp"][0][:, 9])
    assert len(plotRAO(raw, [], display=False)[1].axes[0].get_lines()) == 4


def test_all_the_data_of_a_vessel(raw: dict, vessel: dict, tmp_path: Path) -> None:
    out = plotHydroVesselData(vessel, basename=tmp_path / "supply", display=False)
    assert sorted(out) == [3, 4, 50, 51, 100, 101, 201]
    assert (tmp_path / "supply_fig201.png").exists()
    without = {key: value for key, value in raw.items() if key != "drift"}
    assert sorted(plotHydroVesselData(without, False, display=False)) == [101, 201]


def speed_vessel() -> dict:
    """A small vessel with two speeds and roll damping, as VERES gives."""
    freqs = np.array([0.5, 1.0, 1.5])
    shape = (6, 6, 3, 2)
    values = np.arange(np.prod(shape), dtype=float).reshape(shape)
    return {
        "freqs": freqs,
        "velocities": np.array([0.0, 5.0]),
        "A": values,
        "B": 2 * values,
        "roll": {"Bv44": np.full((3, 2), 100.0)},
    }


def test_speed_terms() -> None:
    data = speed_vessel()
    out = plot_speedterms(data, data["A"], data["B"], display=False)
    assert sorted(out) == [1, 2, 3, 4, 101, 102, 201, 202]
    b44 = out[4].axes[4]  # the lateral block of B: 22, 24, 26, 42, 44
    np.testing.assert_allclose(lines(b44)[1], data["B"][3, 3, :, 1] + 100)
    assert [line.get_label() for line in b44.get_lines()] == ["U=0 m/s", "U=5 m/s"]
    one = plot_speedterms(
        data | {"velocities": 0.0},
        data["A"][..., 0],
        data["B"][..., 0],
        display=False,
    )
    assert sorted(one) == [101, 201]


def test_retardation_functions() -> None:
    t = np.linspace(0, 10, 20)
    A = np.zeros((6, 6, 20))
    A[2, 4] = np.sin(t)
    out = plotAterms(t, A, np.tile(np.cos(t)[:, None], 6), display=False)
    data, fit = out[6].axes[1].get_lines()  # element 35
    np.testing.assert_allclose(data.get_ydata(), np.sin(t))
    np.testing.assert_allclose(fit.get_ydata(), np.cos(t))


@pytest.mark.parametrize(
    ("call", "message"),
    [
        (lambda v: plotTF(v, "other", "rads"), "motion"),
        (lambda v: plotTF(v, "force", "days"), "x_axis"),
        (lambda v: plotTF(v, "force", "rads", velno=1), "velno"),
        (lambda v: plotWD(v | {"drift": None}), "wave-drift"),
        (lambda v: plotWD(v | {"drift": {"w": 1, "coeff": [1]}}), "surge"),
        (lambda v: plotBv(v), "computeManeuveringModel"),
        (lambda v: plotABC(v, "M"), "mtrx"),
        (lambda v: plotABC(v, "A", velno=1), "velno"),
        (lambda v: plotAB_eq(v, "C"), "'A' or 'B'"),
        (lambda v: plotAB_eq(v, "A"), "computeManeuveringModel"),
        (lambda v: plotRAO(v, [5]), "Heading 5 deg"),
        (lambda v: plotAterms([0, 1], np.zeros((6, 6, 2)), np.zeros((2, 2))), "imp"),
        (lambda v: plot_speedterms(v | {"velocities": range(6)}, 0, 0), "5"),
    ],
)
def test_bad_arguments_are_rejected(raw: dict, call: Any, message: str) -> None:
    without_equivalents = raw | {"powerBased": {}}
    with pytest.raises(ValueError, match=message):
        call(without_equivalents)


def test_the_headings_must_be_every_ten_degrees(raw: dict) -> None:
    rao = raw["forceRAO"]
    half = {key: np.array([a[:, :18] for a in rao[key]]) for key in ("amp", "phase")}
    with pytest.raises(ValueError, match="every 10 deg"):
        plotTF(raw | {"forceRAO": rao | half}, "force", "rads", display=False)
