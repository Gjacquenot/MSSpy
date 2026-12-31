"""Check an installed msspy, such as a freshly built wheel.

Usage: python tools/check_install.py

It imports every module, reads every data file and runs a simulation from the
command line, with its figures when Matplotlib is installed. It refuses to run
on the source tree, as with an editable install.
"""

import importlib
import importlib.util
import os
import pkgutil
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from scipy.io import loadmat

import msspy

SOURCE = Path(__file__).resolve().parents[1] / "msspy"


def run(*arguments: str) -> str:
    """The output of the installed ``msspy`` command."""
    command = shutil.which("msspy")
    if command is None:
        raise SystemExit("the msspy command is not installed")
    environment = os.environ | {"MPLBACKEND": "Agg", "PYTHONUTF8": "1"}
    result = subprocess.run(
        [command, *arguments], capture_output=True, text=True, env=environment
    )
    if result.returncode:
        raise SystemExit(f"msspy {' '.join(arguments)} failed:\n{result.stderr}")
    return result.stdout


def main() -> int:
    package = Path(msspy.__file__).resolve().parent
    if package == SOURCE:
        print("this is the source tree: install the wheel first", file=sys.stderr)
        return 1

    modules = [
        module.name
        for module in pkgutil.walk_packages(msspy.__path__, "msspy.")
        if not module.name.endswith("__main__")
    ]
    for name in modules:
        importlib.import_module(name)

    data = sorted(package.rglob("*.mat"))
    if not data or not (package / "py.typed").exists():
        print("data files are missing", file=sys.stderr)
        return 1
    for path in data:
        loadmat(path)

    if "SIMremus100" not in run():
        print("msspy does not list its simulations", file=sys.stderr)
        return 1
    figures = importlib.util.find_spec("matplotlib") is not None
    with tempfile.TemporaryDirectory() as folder:
        basename = str(Path(folder, "remus"))
        options = ("--basename", basename) if figures else ()
        run("SIMremus100", "--T-final", "1", "--no-display", *options)
        if figures and not Path(f"{basename}_fig1.png").exists():
            print("no figure was saved", file=sys.stderr)
            return 1

    print(
        f"msspy {msspy.__version__}: {len(modules)} modules, {len(data)} data files"
        f" and SIMremus100 {'with' if figures else 'without'} figures"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
