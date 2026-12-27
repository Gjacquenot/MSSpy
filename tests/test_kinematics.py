import json
from pathlib import Path

import numpy as np
import pytest

from pymss_marine.library.kinematics import Smtrx, ssa

DATA = Path(__file__).parent / "golden" / "data"


def load(name):
    return json.loads((DATA / f"{name}.json").read_text())


@pytest.mark.parametrize("case", load("Smtrx"))
def test_Smtrx_matches_octave(case):
    np.testing.assert_allclose(Smtrx(case["a"]), case["S"], rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("case", load("ssa"), ids=lambda c: c["unit"])
def test_ssa_matches_octave(case):
    np.testing.assert_allclose(
        ssa(case["angle"], case["unit"]), case["wrapped"], rtol=1e-12, atol=1e-12
    )


def test_ssa_rejects_unknown_unit():
    with pytest.raises(ValueError):
        ssa(1.0, "grad")
