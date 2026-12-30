"""Marine craft models and their simulations (upstream: CRAFT).

The simulations are in the ``*_sim.py`` modules. This module also holds the
command line that runs them, and the examples and demos: ``python -m msspy NAME``.
The options of a program are the arguments of its function.
"""

import argparse
import inspect
import sys
from collections.abc import Callable, Iterator, Mapping, Sequence
from types import ModuleType
from typing import Any

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]

PROGRAM = "python -m msspy"
# The docstrings end with the header of the MATLAB file, under this heading
MATLAB_HEADING = "MATLAB documentation\n--------------------\n"


class MatlabRng:
    """The uniform numbers of MATLAB's ``rng(seed); rand``, for the same waves."""

    def __init__(self, seed: int = 1) -> None:
        self._state = np.random.RandomState(seed)

    def random(self, size: int | None = None) -> float | Array:
        return self._state.random_sample(size)


def description(item: Callable[..., Any]) -> str:
    """The first line of a docstring, without the code markup."""
    return (inspect.getdoc(item) or "").split("\n")[0].replace("``", "")


def docstring_of(function: Callable[..., Any]) -> tuple[str, dict]:
    """Split a docstring into its text and the entries of its ``Parameters``.

    The MATLAB documentation is left out, so that ``--help`` stays short.
    """
    doc = (inspect.getdoc(function) or "").split(MATLAB_HEADING)[0].replace("``", "")
    text, _, section = doc.partition("\nParameters\n----------\n")
    section, _, rest = section.partition("\n\n")
    entries, name = {}, ""
    for line in section.splitlines():
        if line.startswith(" "):
            entries[name].append(line.strip())
        else:
            name = line
            entries[name] = []
    text = f"{text.strip()}\n\n{rest}".strip()
    return text, {name: "\n".join(lines) for name, lines in entries.items()}


def _default(value: object, text: str) -> str:
    """How ``--help`` shows the default of an option described by ``text``."""
    if value is None:
        return ""  # the description says what happens without the option
    if "(rad)" in text:
        return f"default: {value:g} ({np.rad2deg(value):g} deg)"
    return f"default: {value}"


def _add_option(
    parser: argparse.ArgumentParser,
    parameter: inspect.Parameter,
    value: object,
    text: str = "",
) -> None:
    """Add the option of one argument of the function, if it can be typed."""
    flag = "--" + parameter.name.rstrip("_").replace("_", "-")
    options = {"dest": parameter.name, "default": argparse.SUPPRESS}
    required = value is inspect.Parameter.empty
    shown = "required" if required else _default(value, text)
    shown = "\n".join(filter(None, (text, shown)))
    if required:
        options["required"] = True
        value = parameter.annotation()  # float() or int()
    if isinstance(value, bool):
        options["action"] = argparse.BooleanOptionalAction
    elif isinstance(value, tuple):
        options |= {"type": float, "nargs": "+", "metavar": "VALUE"}
    elif isinstance(value, str):
        options |= {"type": str, "metavar": "TEXT"}
    elif isinstance(value, int | float):
        # ArrayLike arguments with a default such as 1 also take 0.5
        whole = parameter.annotation is int
        options["type"] = int if whole else float
        options["metavar"] = "N" if whole else "X"
    elif value is None and parameter.annotation == float | None:
        options |= {"type": float, "metavar": "X"}
    else:
        return  # a mapping or another object: only from Python
    parser.add_argument(flag, help=shown.replace("%", "%%"), **options)


def parser_of(
    name: str, function: Callable[..., Any], settings: dict
) -> argparse.ArgumentParser:
    """The options of a program, with ``settings`` in place of some defaults."""
    text, entries = docstring_of(function)
    parser = argparse.ArgumentParser(
        prog=f"{PROGRAM} {name}",
        description=text,
        epilog="Angles are in radians unless the text above says otherwise.",
        formatter_class=argparse.RawTextHelpFormatter,
        allow_abbrev=False,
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
    if animate_function(name, function):
        parser.add_argument(
            "--animate",
            action="store_true",
            help="also replay the run; --basename saves it as BASENAME_anim.gif",
        )
    parameters = inspect.signature(function).parameters
    if "rng" in parameters:
        parser.add_argument(
            "--seed",
            type=int,
            help="seed of the random numbers, such as noise, waves or currents",
        )
    for parameter in parameters.values():
        if parameter.name != "rng":
            value = settings.get(parameter.name, parameter.default)
            _add_option(parser, parameter, value, entries.get(parameter.name, ""))
    return parser


def arguments_of(name: str, settings: dict, args: dict) -> dict:
    """The keyword arguments of the call: ``settings``, then the parsed options.

    ``settings["rng"]``, if any, makes the generator used without ``--seed``.
    """
    keywords = dict(settings)
    make_rng = keywords.pop("rng", None)
    seed = args.pop("seed", None)
    if seed is not None:
        if name == "exManeuveringModel":  # it takes a factory, one per vessel
            keywords["rng"] = lambda: np.random.default_rng(seed)
        else:
            keywords["rng"] = np.random.default_rng(seed)
    elif make_rng is not None:
        keywords["rng"] = make_rng()
    return keywords | args


def plot_function(
    name: str, function: Callable[..., Any], keywords: dict
) -> Callable[..., Any] | None:
    """Return the function that draws the figures of a program, or ``None``.

    ``plotName`` is in the module of the function that the program ``Name`` calls.
    """
    if name == "ManDemo":  # it runs one of three examples
        name = ("exTurnCircle", "exZigZag", "exPullout")[keywords["demo"] - 1]
        function = getattr(sys.modules[function.__module__], name)
    module = sys.modules[function.__module__]
    return getattr(module, "plot" + name[0].upper() + name[1:], None)


def animate_function(
    name: str, function: Callable[..., Any]
) -> Callable[..., Any] | None:
    """Return ``animateName`` of the module of ``function``, or ``None``."""
    return getattr(sys.modules[function.__module__], "animate" + name, None)


def summary(data: Mapping | list, indent: str = "") -> str:
    """The fields of an output, with the size of the long arrays."""
    if isinstance(data, list):
        data = dict(enumerate(data))
    lines = []
    for key, value in data.items():
        if hasattr(value, "_asdict"):
            value = value._asdict()
        if isinstance(value, dict):
            lines += [f"{indent}{key}:", summary(value, indent + "  ")]
            continue
        if isinstance(value, np.ndarray) and value.size > 12:
            text = f"array of shape {value.shape}"
        elif isinstance(value, np.ndarray):
            text = np.array2string(value, precision=4).replace("\n", "")
        elif isinstance(value, float):
            text = f"{value:g}"
        else:
            text = str(value)
        lines.append(f"{indent}{key}: {text}")
    return "\n".join(lines)


def run(
    function: Callable[..., Any],
    argv: Sequence[str] | None = None,
    settings: Mapping | None = None,
    name: str | None = None,
) -> int:
    """Call ``function`` as the command line asks, then draw its figures.

    With ``--animate``, the animation opens with the figures.

    Without figures, or with ``--no-display`` and no ``--basename``, the fields
    of the output are printed.
    """
    name = name or function.__name__
    settings = settings or {}
    args = vars(parser_of(name, function, settings).parse_args(argv))
    basename, display = args.pop("basename"), args.pop("display")
    animated = args.pop("animate", False)
    keywords = arguments_of(name, settings, args)
    try:
        data = function(**keywords)
    except ValueError as error:
        print(f"{PROGRAM} {name}: {error}", file=sys.stderr)
        return 2
    # Matplotlib is only needed when figures are shown or saved
    draw = (display or basename) and plot_function(name, function, keywords)
    if not draw:
        print(summary(data))
        return 0
    if animated:
        animate = animate_function(name, function)
        if display:
            import matplotlib.pyplot as plt

            with plt.ion():  # do not wait: the window stays with the figures
                # An animation stops if nothing refers to it
                _shown = animate(data, basename=basename, display=True)
        else:
            animate(data, basename=basename, display=False)
        if basename:
            print(f"saved {basename}_anim.gif")
    for number in draw(data, basename=basename, display=display):
        if basename:
            print(f"saved {basename}_fig{number}.png")
    return 0


def simulations_of(
    module: ModuleType,
) -> Iterator[tuple[str, Callable[..., Any], dict]]:
    """Yield ``(name, function, settings)`` for each simulation of a module.

    A simulation is a public ``SIM*`` function. The module can give it, in
    ``SETTINGS``, other starting values than the defaults of the function and,
    in ``PROGRAMS``, another function to call from the command line.
    """
    programs = getattr(module, "PROGRAMS", {})
    settings = getattr(module, "SETTINGS", {})
    for name, function in inspect.getmembers(module, inspect.isfunction):
        if name.startswith("SIM") and function.__module__ == module.__name__:
            yield name, programs.get(name, function), settings.get(name, {})


def run_module(module_name: str, argv: Sequence[str] | None = None) -> int:
    """``python -m msspy.craft.auv_sim NAME [options]``, for one module."""
    argv = sys.argv[1:] if argv is None else argv
    module = sys.modules[module_name]
    found = {name: rest for name, *rest in simulations_of(module)}
    if not argv or argv[0] not in found:
        program = f"python -m {module.__spec__.name}"  # also when run as __main__
        print(f"usage: {program} NAME [options], with NAME one of {', '.join(found)}")
        return 0 if not argv or argv[0] in ("-h", "--help") else 2
    function, settings = found[argv[0]]
    return run(function, argv[1:], settings, argv[0])
