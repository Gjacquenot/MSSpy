"""Sphinx configuration of the documentation.

The guide is not written twice: its pages are cut out of ``README.md`` and the
quick reference each time the documentation is built, and there is one page per
module of the package. The pictures of the first page are drawn by the code of
the README. All of this is in folders that git ignores.
"""

import inspect
import pkgutil
import re
import shutil
import warnings
from pathlib import Path

import msspy

DOCS = Path(__file__).parent
ROOT = DOCS.parent
REPOSITORY = "https://github.com/Gjacquenot/MSSpy"
# where the README finds the pictures that the build draws
PICTURES = "https://msspy.readthedocs.io/en/latest/_images/"
QUICK_REFERENCE = "MSSpy Quick Reference.md"

project = "MSSpy"
author = "Guillaume Jacquenot"
copyright = f"2027, {author}"
release = version = msspy.__version__

extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
]
exclude_patterns = ["_build"]
html_theme = "furo"
html_title = f"MSSpy {release}"
html_theme_options = {
    # most pages are generated, so there is no source to view or edit on GitHub
    "top_of_page_buttons": [],
}
# The anchors of GitHub, so that the links of the README work
myst_heading_anchors = 4
autodoc_default_options = {
    "members": True,
    "undoc-members": True,
    "show-inheritance": True,
    "exclude-members": "Array",
}
autodoc_member_order = "bysource"
# show default values as written, not np.float64(0.52...)
autodoc_preserve_defaults = True


# ---- The guide, from the README -------------------------------------------

# The sections of the README in each page: (page, title, headings)
PAGES = (
    ("getting-started", "Getting started", ["Getting started"]),
    ("library", "The library", ["The library"]),
    ("simulations", "Simulations", ["Simulations"]),
    ("examples", "Examples and demos", ["Examples", "Demos"]),
    ("scenario", "Create your own scenario", ["Create your own scenario"]),
    ("conventions", "Conventions", ["Conventions"]),
    ("differences", "Differences from MATLAB", ["Differences from MATLAB"]),
    ("development", "Development", ["Development"]),
    (
        "about",
        "About the port",
        ["Status of the port", "How to cite", "License"],
    ),
)


def slug(heading: str) -> str:
    """The anchor that GitHub gives to a heading."""
    return re.sub(r"[^\w\- ]", "", heading.lower()).replace(" ", "-")


def headings(text: str) -> list[tuple[int, int, str]]:
    """``(line number, level, title)``: a ``#`` in a code block is a comment."""
    found, code = [], False
    for number, line in enumerate(text.splitlines()):
        if line.startswith("```"):
            code = not code
        elif not code and (match := re.match(r"(#+) (.+)$", line)):
            found.append((number, len(match[1]), match[2]))
    return found


def section(text: str, title: str) -> tuple[int, list[str]]:
    """The level and the lines of a section, its heading first."""
    lines, found = text.splitlines(), headings(text)
    start, level = next((n, lv) for n, lv, t in found if t == title)
    end = next((n for n, lv, _ in found if n > start and lv <= level), len(lines))
    return level, lines[start:end]


def set_level(lines: list[str], change: int) -> str:
    """Move every heading by ``change`` levels."""
    text = "\n".join(lines)
    for number, level, title in headings(text):
        lines[number] = f"{'#' * (level + change)} {title}"
    return "\n".join(lines).strip() + "\n"


def module_page(path: str) -> str | None:
    """The API page of a file or folder of the package, if it has one."""
    name = path.removesuffix("/").removesuffix("__init__.py").removesuffix(".py")
    name = name.removesuffix("/").replace("/", ".")
    return f"api/{name}" if name in ["msspy", *module_names()] else None


def relink(text: str, page: str, anchors: dict[str, str]) -> str:
    """Point the links of a README section at pages, or at GitHub."""

    def target(match: re.Match) -> str:
        link = match[1]
        if link.startswith(("http://", "https://")):
            return match[0]
        if link.startswith("#"):
            other = anchors.get(link[1:])
            if other is None or other.split("#")[0] == page:
                return match[0]
            name, _, anchor = other.partition("#")
            return f"]({name}.md" + (f"#{anchor})" if anchor else ")")
        if link == QUICK_REFERENCE.replace(" ", "%20"):
            return "](quick-reference.md)"
        if link == "README.md":
            return "](../index.md)"
        if module := module_page(link):
            return f"](../{module}.rst)"
        return f"]({REPOSITORY}/blob/main/{link})"

    return re.sub(r"\]\(([^)\s]+)\)", target, text)


def write_guide() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    # the page that holds each anchor of the README
    first = ("quick-start", "what-the-repository-contains")
    anchors = {anchor: f"../index#{anchor}" for anchor in first}
    for page, title, titles in PAGES:
        for name in titles:
            for _, _, heading in headings("\n".join(section(readme, name)[1])):
                anchors[slug(heading)] = (
                    page if heading == title else f"{page}#{slug(heading)}"
                )

    out = DOCS / "guide"
    out.mkdir(exist_ok=True)
    for page, title, titles in PAGES:
        parts = []
        for name in titles:
            level, lines = section(readme, name)
            if len(titles) == 1:
                parts.append(set_level(lines, 1 - level))
            else:
                parts.append(set_level(lines, 2 - level))
        text = "\n".join(parts)
        if len(titles) > 1:
            text = f"# {title}\n\n{text}"
        (out / f"{page}.md").write_text(relink(text, page, anchors), encoding="utf-8")

    reference = (ROOT / QUICK_REFERENCE).read_text(encoding="utf-8")
    # the sidebar replaces the table of contents
    contents = r"\n## Table of Contents\n.*?(?=\n## )"
    reference = re.sub(contents, "", reference, flags=re.DOTALL)
    (out / "quick-reference.md").write_text(
        relink(reference, "quick-reference", {}), encoding="utf-8"
    )

    # The first page: what the README says before and after its table of contents
    introduction = readme.split("\n## Table of Contents\n")[0]
    introduction = re.sub(r"^\[!\[.*\n", "", introduction, flags=re.MULTILINE)
    level, lines = section(readme, "What the repository contains")
    text = f"{introduction.rstrip()}\n\n{set_level(lines, 0)}"
    text = (
        relink(text, "", anchors)
        .replace("](../", "](")
        .replace("](quick-reference.md)", "](guide/quick-reference.md)")
    )
    for page, _, _ in PAGES:
        text = re.sub(rf"\]\({page}\.md(?=[#)])", f"](guide/{page}.md", text)
    # the pictures of this build, not those of the published site
    text = text.replace(PICTURES, "guide/")
    (out / "introduction.txt").write_text(text, encoding="utf-8")


# ---- The pictures, from the code of the README ----------------------------


def run_code(title: str) -> dict:
    """Run the Python code of a section of the README, and return its names."""
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    lines = "\n".join(section(readme, title)[1])
    code = re.search(r"^```python\n(.*?)^```", lines, re.MULTILINE | re.DOTALL)[1]
    names: dict = {}
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*non-interactive")  # plt.show
        exec(compile(code, f"README.md, {title}", "exec"), names)
    return names


def draw_pictures() -> None:
    """Draw ``mission.gif`` and ``quickstart.png``, which the README shows."""
    import matplotlib

    matplotlib.use("Agg")  # no window
    import matplotlib.pyplot as plt
    from matplotlib.animation import PillowWriter

    from msspy.library.animation import FPS, GIF_DPI, animateShip

    out = DOCS / "guide"

    plt.close("all")
    run_code("Quick start")
    plt.gcf().savefig(out / "quickstart.png", dpi=100)

    mission = run_code("Write a mission for an underwater vehicle")
    animation = animateShip(
        mission["north"],
        mission["east"],
        shipSize=0.08,
        time=mission["t"],
        title="REMUS 100",
        display=False,
    )
    figure = animation._fig  # to add the waypoints to the animated path
    figure.set_size_inches(6, 6)
    waypoints = mission["waypoints"]
    figure.axes[0].plot(waypoints.y, waypoints.x, "ko--", linewidth=1, zorder=1)
    animation.save(out / "mission.gif", writer=PillowWriter(fps=FPS), dpi=GIF_DPI)
    plt.close("all")


# ---- The API, from the docstrings -----------------------------------------


def module_names() -> list[str]:
    """The public modules of the package."""
    return sorted(
        item.name
        for item in pkgutil.walk_packages(msspy.__path__, "msspy.")
        if not any(part.startswith("_") for part in item.name.split("."))
    )


def write_api() -> None:
    out = DOCS / "api"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir()
    names = module_names()
    for name in ["msspy", *names]:
        children = [n for n in names if n.rsplit(".", 1)[0] == name]
        text = [f"``{name}``", "=" * (len(name) + 4), "", f".. automodule:: {name}", ""]
        if children:
            text += [".. toctree::", "   :maxdepth: 1", ""]
            text += [f"   {child}" for child in children] + [""]
        (out / f"{name}.rst").write_text("\n".join(text), encoding="utf-8")


def keep_choices(lines: list[str]) -> list[str]:
    """Keep one choice per line in the descriptions of ``Parameters``.

    A description such as ``1: Euler angles`` / ``2: unit quaternions`` is made
    a line block, else its lines would run together.
    """
    out, entry = [], []
    parameters = False

    def close() -> None:
        if any(re.match(r"\s*[\w.+-]+: ", line) for line in entry[1:]):
            entry[:] = [re.sub(r"^(\s+)", r"\1| ", line) for line in entry]
        out.extend(entry)
        entry.clear()

    for line in lines:
        if parameters and line.startswith(" "):
            entry.append(line)
            continue
        close()
        if set(line) == {"-"} and out and out[-1] == "Parameters":
            parameters = True
        elif not line:
            parameters = False
        out.append(line)
    close()
    return out


def format_docstring(
    app: object, what: str, name: str, obj: object, options: object, lines: list[str]
) -> None:
    """Keep the layout of the MATLAB headers, which are free text."""
    text = "\n".join(lines)
    heading = "MATLAB documentation\n--------------------\n"
    python, found, matlab = text.partition(heading)
    result = keep_choices(python.rstrip().splitlines())
    if found:
        # two blank lines end a section such as Parameters
        result += ["", "", ".. rubric:: MATLAB documentation", ""]
        result += [".. code-block:: text", ""]
        matlab = inspect.cleandoc(matlab).replace("``", "")
        result += [f"   {line}".rstrip() for line in matlab.splitlines()]
    lines[:] = [*result, ""]


def setup(app: object) -> None:
    write_api()
    write_guide()
    draw_pictures()
    # before napoleon, which reads the sections of the docstrings
    app.connect("autodoc-process-docstring", format_docstring, priority=400)
