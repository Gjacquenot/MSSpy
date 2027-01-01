"""The wave conventions that the README states, checked on the vessel data."""

import numpy as np
import pytest

from msspy.hydro.vessels import loadVessel

# (degree of freedom, column of the direction: 10 degrees each, phase in degrees)
LONG_WAVES = {
    "surge, following sea": (0, 0, -90),
    "sway, waves towards starboard": (1, 9, -90),
    "heave, following sea": (2, 0, 180),
}
HULLS = ["s175", "supply", "tanker", "fpso", "semisub", "remus100"]


@pytest.mark.parametrize("hull", HULLS)
def test_motion_raos_follow_a_water_particle_in_long_waves(hull: str) -> None:
    rao = loadVessel(f"{hull}.mat")["motionRAO"]
    longest = int(np.argmax(np.ravel(rao["w"]) > 0.1))
    for name, (dof, column, expected) in LONG_WAVES.items():
        amplitude = np.asarray(rao["amp"][dof])[longest, column]
        phase = np.asarray(rao["phase"][dof])[longest, column]
        error = np.angle(np.exp(1j * (phase - np.deg2rad(expected))))
        assert amplitude == pytest.approx(1, abs=0.05), name
        assert np.rad2deg(abs(error)) < 5, name
