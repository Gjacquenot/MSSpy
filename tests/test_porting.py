"""Check that porting.toml agrees with the pinned upstream submodule."""

import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
# MATLAB files whose documentation has no Python function to go with
NO_DOCUMENTATION = {
    "HYDRO/utils/freqs.m",  # msspy evaluates the polynomials itself
    "HYDRO/utils/invfreqs.m",  # the docstring only says it is a port
    "HYDRO/utils/plotSIMhydroVessel.m",  # it has no header
}


@pytest.mark.skipif(
    not (ROOT / "upstream" / "MSS" / ".git").exists(),
    reason="submodule not checked out",
)
def test_ported_files_match_pinned_upstream() -> None:
    result = subprocess.run(
        [sys.executable, ROOT / "tools" / "upstream_status.py"],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_ported_files_carry_their_matlab_documentation() -> None:
    with (ROOT / "porting.toml").open("rb") as file:
        ports = tomllib.load(file)["port"]
    missing = [
        port["source"]
        for port in ports
        if port["source"].endswith(".m")
        and port["source"] not in NO_DOCUMENTATION
        and f"From ``{port['source']}``:"
        not in (ROOT / port["target"]).read_text(encoding="utf-8")
    ]
    assert not missing
