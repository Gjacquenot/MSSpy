"""Run the simulations, examples and demos from the command line.

::

    python -m msspy                          # list what can be run
    python -m msspy SIMfrigate               # simulate and show the figures
    python -m msspy exEKF --basename out/ekf --no-display
    python -m msspy SIMremus100 --help       # the options of one program
    python -m msspy guiSIMhydroVessel        # the setup window of SIMhydroVessel

The same command is installed as ``msspy``.
"""

import argparse
import difflib
import functools
import importlib
import inspect
import sys
from collections.abc import Callable, Iterator
from types import ModuleType
from typing import Any

from .craft import PROGRAM, description, docstring_of, run, simulations_of

# The modules with runnable functions, by the heading of their list
MODULES = {
    "Simulations": (
        "craft.auv_sim",
        "craft.hydrovessel_sim",
        "craft.rov_sim",
        "craft.ship_sim",
        "craft.snake_sim",
        "craft.uav_sim",
        "craft.usv_sim",
        "ins.sim",
    ),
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
    "Windows": ("hydro.gui",),
}
_PREFIXES = {"Examples": "ex", "Demos": "", "Windows": "gui"}


def _runnable(
    module: ModuleType, heading: str
) -> Iterator[tuple[str, Callable[..., Any], dict]]:
    """Yield ``(name, function, settings)`` for the programs of a module."""
    if heading == "Simulations":
        yield from simulations_of(module)
        return
    for name, function in inspect.getmembers(module, inspect.isfunction):
        if (
            function.__module__ == module.__name__
            and name.startswith(_PREFIXES[heading])
            and not name.startswith(("_", "plot"))  # a demo module has its figures
        ):
            yield name, function, {}


def open_window(
    function: Callable[[], None], name: str, argv: list | None = None
) -> int:
    """Open the window of a program; it has no option but ``--help``."""
    parser = argparse.ArgumentParser(
        prog=f"{PROGRAM} {name}",
        description=docstring_of(function)[0],
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.parse_args(argv)
    try:
        function()
    except (ImportError, RuntimeError) as error:  # no Tkinter, or no screen
        print(f"{PROGRAM} {name}: {error}", file=sys.stderr)
        return 2
    return 0


def programs() -> dict:
    """Map each name to ``(heading, description, runner)``, in the listed order.

    ``runner(argv)`` runs the program with the options ``argv``.
    """
    found = {}
    for heading, modules in MODULES.items():
        section = {}
        for module_name in modules:
            module = importlib.import_module(f"{__package__}.{module_name}")
            for name, function, settings in _runnable(module, heading):
                if heading == "Windows":
                    runner = functools.partial(open_window, function, name)
                else:
                    runner = functools.partial(
                        run, function, settings=settings, name=name
                    )
                section[name] = (heading, description(function), runner)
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
