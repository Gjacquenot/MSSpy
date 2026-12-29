"""The table of contents of the README follows its headings."""

import re
from pathlib import Path

README = Path(__file__).parents[1] / "README.md"
TITLE = "Table of Contents"


def anchor(heading: str) -> str:
    """The anchor that GitHub gives to a heading."""
    return re.sub(r"[^\w\- ]", "", heading.lower()).replace(" ", "-")


def test_table_of_contents_matches_the_headings() -> None:
    text = README.read_text(encoding="utf-8")
    # A # in a code block is a comment, not a heading
    prose = re.sub(r"^```.*?^```", "", text, flags=re.MULTILINE | re.DOTALL)
    headings = [
        (marks, title)
        for marks, title in re.findall(r"^(#{2,}) (.+)$", prose, re.MULTILINE)
        if title != TITLE
    ]
    # Sections are at the left, and each level below them is indented once more
    expected = [
        f"{'  ' * (len(marks) - 2)}- [{title}](#{anchor(title)})"
        for marks, title in headings
    ]
    contents = prose.split(f"\n## {TITLE}\n")[1].split("\n## ")[0]
    assert contents.strip("\n").split("\n") == expected

    # GitHub would number the anchor of a repeated heading
    anchors = [anchor(title) for _, title in headings]
    assert len(set(anchors)) == len(anchors)
