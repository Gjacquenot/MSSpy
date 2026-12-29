"""Check that porting.toml agrees with the pinned upstream submodule."""

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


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
