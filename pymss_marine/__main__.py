"""Run the simulations, examples and demos from the command line.

::

    python -m pymss_marine                          # list what can be run
    python -m pymss_marine SIMfrigate               # simulate and show the figures
    python -m pymss_marine exEKF --basename out/ekf --no-display
    python -m pymss_marine SIMremus100 --help       # the options of one program

The same command is installed as ``pymss-marine``.
"""

import difflib
import functools
import importlib
import inspect
import pkgutil
import sys

from . import scripts
from .scripts._cli import PROGRAM, description, run

# The modules with runnable examples and demos, by the heading of their list
MODULES = {
    "Examples": (
        "examples.analysis",
        "examples.control",
        "examples.estimation",
        "examples.forces",
        "examples.hydrostatics",
        "examples.maneuvering",
        "examples.paths",
        "examples.vehicle_control",
        "examples.waves",
    ),
    "Demos": ("demos", "fdi.demos"),
}
_PREFIXES = {"Examples": "ex", "Demos": ""}


def _simulations() -> dict:
    """The ``run_SIM*.py`` modules of ``pymss_marine.scripts``."""
    found = {}
    for info in pkgutil.iter_modules(scripts.__path__):
        if info.name.startswith("run_"):
            module = importlib.import_module(f"{scripts.__name__}.{info.name}")
            name = info.name.removeprefix("run_")
            found[name] = ("Simulations", description(module), module.main)
    return found


def _functions(heading: str) -> dict:
    """The public functions of the modules listed under ``heading``."""
    found = {}
    for name in MODULES[heading]:
        module = importlib.import_module(f"{__package__}.{name}")
        for key, function in inspect.getmembers(module, inspect.isfunction):
            if (
                function.__module__ == module.__name__
                and key.startswith(_PREFIXES[heading])
                and not key.startswith("_")
            ):
                runner = functools.partial(run, function, name=key)
                found[key] = (heading, description(function), runner)
    return found


def programs() -> dict:
    """Map each name to ``(heading, description, runner)``, in the listed order.

    ``runner(argv)`` runs the program with the options ``argv``.
    """
    found = {}
    for section in (_simulations(), *map(_functions, MODULES)):
        found.update(sorted(section.items(), key=lambda item: item[0].lower()))
    return found


def listing(found: dict) -> str:
    """The list of everything that can be run."""
    width = max(map(len, found))
    lines = [f"usage: {PROGRAM} NAME [options]"]
    heading = None
    for name, (section, text, _) in found.items():
        if section != heading:
            heading = section
            lines += ["", f"{heading}:"]
        lines.append(f"  {name:{width}}  {text}")
    lines += ["", f"The options of one program: {PROGRAM} NAME --help"]
    return "\n".join(lines)


def main(argv: list | None = None) -> int:
    """Run the program named by the first argument; list them without one."""
    argv = sys.argv[1:] if argv is None else argv
    found = programs()
    if not argv or argv[0] in ("-h", "--help", "list"):
        print(listing(found))
        return 0
    name, *rest = argv
    if name not in found:
        close = difflib.get_close_matches(name, found, n=3)
        hint = f" Did you mean {', '.join(close)}?" if close else ""
        print(f"{PROGRAM}: no program named {name!r}.{hint}", file=sys.stderr)
        return 2
    return found[name][2](rest)


if __name__ == "__main__":
    sys.exit(main())
