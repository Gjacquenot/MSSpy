"""The figures of the FDI toolbox."""

from pathlib import Path

import numpy as np
import pytest

from msspy.fdi import demos, plots, radiation

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")

W = np.linspace(0.1, 6, 40)
KRAD = (np.array([0.0, 2.0, 0.0]), np.array([1.0, 1.0, 1.0]))  # 2s/(s^2+s+1)


def response(w: np.ndarray) -> np.ndarray:
    return 2j * w / (1 - w**2 + 1j * w)


A = 5 + response(W).imag / W  # added mass 5 at infinite frequency
B = response(W).real


def curve(axes: object, label: str) -> tuple[np.ndarray, np.ndarray]:
    line = next(line for line in axes.lines if line.get_label().startswith(label))
    return line.get_xdata(), line.get_ydata()


def test_EditAB_shows_what_is_left_out() -> None:
    figure = plots.plotEditAB(A, B, W, wmin=1, wmax=4, wild=2.0, display=False)[101]
    used, _ = curve(figure.axes[0], "Used")
    Wmod = radiation.EditAB(A, B, W, wmin=1, wmax=4, wild=2.0)[2]
    np.testing.assert_allclose(used, Wmod)
    np.testing.assert_allclose(curve(figure.axes[1], "Left out")[0], W)
    everything = plots.plotEditAB(A, B, W, display=False)[101]
    assert [line.get_label() for line in everything.axes[0].lines] == ["Used"]


@pytest.mark.parametrize("LogScale", [True, False])
def test_identification_plots(LogScale: bool) -> None:
    K = response(W)
    for plot in (plots.plotIdent_retardation_FD, plots.plotIdent_retardation_FDna):
        figure = plot(W, K, KRAD, LogScale=LogScale, display=False)[1]
        magnitude, phase = figure.axes
        w, found = curve(magnitude, "Estimate")
        # MATLAB's wminFactor*W(1):wsFactor*(W(2)-W(1)):wmaxFactor*W(end)
        assert w[0] == pytest.approx(0.01) and w[-1] <= 30
        assert w[1] - w[0] == pytest.approx(0.1 * (W[1] - W[0]))
        expected = np.abs(response(w))
        np.testing.assert_allclose(
            found, 20 * np.log10(expected) if LogScale else expected
        )
        np.testing.assert_allclose(
            curve(phase, "Estimate")[1], np.angle(response(w), deg=True)
        )
        assert magnitude.get_xscale() == ("log" if LogScale else "linear")


def test_the_model_with_a_known_added_mass() -> None:
    figure = plots.plotFDIRadMod(W, A, B, KRAD, 5.0, Dof=(3, 3), display=False)[102]
    assert len(figure.axes) == 4
    magnitude, _, mass, damping = figure.axes
    assert magnitude.get_title() == "Convolution model DoF 33"
    np.testing.assert_allclose(
        curve(magnitude, "Data")[1], 20 * np.log10(np.abs(response(W)))
    )
    w, found = curve(mass, "Estimate")
    np.testing.assert_allclose(found, 5 + response(w).imag / w)
    np.testing.assert_allclose(curve(damping, "Estimate")[1], response(w).real)
    assert curve(mass, "Ainf")[1][0] == 5


def test_the_model_without_it() -> None:
    num, den = radiation.ident_retardation_FDna(W, A + B / (1j * W), 2)
    Krad = radiation.FDIRadMod(W, A, 0, B, {"AinfFlag": 0}, order=2)[0]
    figures = plots.plotFDIRadMod(W, A, B, Krad, num[0], {"AinfFlag": 0}, display=False)
    assert list(figures) == [102, 103]
    assert len(figures[102].axes) == 2
    magnitude = figures[103].axes[0]
    w, found = curve(magnitude, "Estimate")
    s = 1j * w
    np.testing.assert_allclose(
        found, np.abs(np.polyval(num, s) / np.polyval(den, s)), rtol=1e-9
    )


@pytest.mark.parametrize(
    ("name", "numbers"),
    [("Demo_FDIRadMod_WA", [102]), ("Demo_FDIRadMod_NA", [102, 103])],
)
def test_the_demos_save_their_figures(name: str, numbers: list, tmp_path: Path) -> None:
    data = getattr(demos, name)()
    plot = getattr(demos, "plot" + name)
    figures = plot(data, basename=tmp_path / name, display=False)
    assert list(figures) == numbers
    for number in numbers:
        assert (tmp_path / f"{name}_fig{number}.png").is_file()
