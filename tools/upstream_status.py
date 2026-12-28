"""Report upstream changes that affect the port.

Usage: python tools/upstream_status.py [--ref origin/master]

Exits with status 1 if a ported file changed or disappeared at the given ref.
"""

import argparse
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "upstream" / "MSS"


def git(*args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(UPSTREAM), *args], check=True, capture_output=True, text=True
    ).stdout


def blobs(ref: str) -> dict[str, str]:
    """Map each file path at ``ref`` to its blob hash."""
    result = {}
    for line in git("ls-tree", "-r", "-z", ref).split("\0"):
        if line:
            meta, path = line.split("\t", 1)
            result[path] = meta.split()[2]
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ref", default="HEAD", help="upstream ref to compare against")
    ref = parser.parse_args().ref

    ports = tomllib.loads((ROOT / "porting.toml").read_text())["port"]
    current = blobs(ref)

    stale = []
    for port in ports:
        source = port["source"]
        if source not in current:
            stale.append(f"removed or renamed: {source} -> {port['target']}")
        elif current[source] != port["blob"]:
            stale.append(f"changed: {source} -> {port['target']}")

    added = git(
        "diff", "--name-only", "--diff-filter=A", f"HEAD..{ref}", "--", "*.m"
    ).split("\n")
    added = [path for path in added if path]
    total = sum(path.endswith(".m") for path in current)

    ported = sum(port["source"].endswith(".m") for port in ports)
    print(f"Ported {ported} of {total} upstream .m files (ref: {ref})")
    if len(ports) > ported:
        print(f"Data files tracked: {len(ports) - ported}")
    print(f"Ported files needing review: {len(stale)}")
    for line in stale:
        print(f"  {line}")
    print(f"New upstream .m files since the pinned commit: {len(added)}")
    for path in added:
        print(f"  {path}")
    return 1 if stale else 0


if __name__ == "__main__":
    sys.exit(main())
