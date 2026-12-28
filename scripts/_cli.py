"""Command line options shared by the ``run_SIM*.py`` scripts."""

import argparse

import numpy as np


def arguments(description, T_final=None):
    """Parse ``--basename``, ``--no-display`` and ``--T-final``."""
    parser = argparse.ArgumentParser(
        description=description, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--basename", help="save figure n as BASENAME_fig<n>.png at 300 dpi"
    )
    parser.add_argument(
        "--no-display",
        dest="display",
        action="store_false",
        help="do not open the figure windows",
    )
    parser.add_argument(
        "--T-final", type=float, default=T_final, help="simulation time (s)"
    )
    return parser.parse_args()


class MatlabRng:
    """The uniform numbers of MATLAB's ``rng(seed); rand``, for the same waves."""

    def __init__(self, seed=1):
        self._state = np.random.RandomState(seed)

    def random(self, size=None):
        return self._state.random_sample(size)
