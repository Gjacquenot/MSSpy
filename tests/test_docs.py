"""The documentation leaves out no section of the README."""

import runpy
from pathlib import Path

ROOT = Path(__file__).parents[1]


def test_every_section_of_the_readme_is_in_a_page() -> None:
    conf = runpy.run_path(str(ROOT / "docs" / "conf.py"))
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    headings, section = conf["headings"], conf["section"]

    # the first page, the sections of the other pages, and what the sidebar replaces
    titles = ["Quick start", "What the repository contains", "Table of Contents"]
    titles += [title for _, _, of_page in conf["PAGES"] for title in of_page]
    documented = {
        heading
        for title in titles
        for _, _, heading in headings("\n".join(section(readme, title)[1]))
    }
    missing = [t for _, lv, t in headings(readme) if lv > 1 and t not in documented]
    # it only groups sections that have pages of their own
    assert missing == ["MSSpy library"]
