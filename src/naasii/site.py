"""Chapter list and navigation shared by every notebook on the site.

`CHAPTERS` is the single source of truth for the reading order. Notebooks call
`nav("<slug>")` in their first and last cells, the home page calls `toc()`, and
`scripts/build_site.py` exports one page per chapter.
"""

from typing import NamedTuple

import marimo as mo


class Chapter(NamedTuple):
    """One page of the site: `notebooks/<slug>.py` becomes `<slug>.html`."""

    slug: str
    title: str
    kind: str  # "main" or "deep-dive"


# Reading order. A deep dive belongs to the nearest main chapter listed before it.
CHAPTERS = [
    Chapter("index", "Naasii modeling", "main"),
    Chapter("fair-dice", "How should a real d12 behave?", "main"),
    Chapter(
        "chi-squared", "What does the chi-squared distribution measure?", "deep-dive"
    ),
    Chapter(
        "dice-totals", "What totals should we expect from several fair d12s?", "main"
    ),
    Chapter("sets", "When do several d12s make a scoreable set?", "main"),
    Chapter("counting", "What does counting mean in probability?", "deep-dive"),
    Chapter("runs", "When do several d12s make a scoreable run?", "main"),
    Chapter("wild-twelves", "How do wild 12s change scoreable patterns?", "main"),
    Chapter("rerolls", "How do locking and rerolls change a turn?", "main"),
    Chapter("scorecard", "Which patterns can you still score?", "main"),
    Chapter("crow-dice", "What do the Crow dice do to a roll?", "main"),
    Chapter("strategy-map", "What is the best way to play a turn?", "main"),
    Chapter(
        "markov-chains", "How does a strategy become a Markov chain?", "deep-dive"
    ),
    Chapter("whole-game", "What is a scorecard box worth over a whole game?", "main"),
    Chapter(
        "least-squares", "How does least squares put a price on a box?", "deep-dive"
    ),
    Chapter("nizi-abilities", "Are the optional Nizi abilities worth buying?", "main"),
]

HOME_SLUG = "index"


def chapter_link(chapter: Chapter) -> str:
    """Return a markdown link to a chapter's page on the built site."""
    return f"[{chapter.title}]({chapter.slug}.html)"


def find_chapter(slug: str) -> Chapter:
    """Look up a chapter by slug."""
    for chapter in CHAPTERS:
        if chapter.slug == slug:
            return chapter
    raise ValueError(f"unknown chapter slug: {slug!r}")


def main_path() -> list[Chapter]:
    """Return the main-path chapters after the home page, in reading order."""
    return [
        chapter
        for chapter in CHAPTERS
        if chapter.kind == "main" and chapter.slug != HOME_SLUG
    ]


def parent_chapter(slug: str) -> Chapter:
    """Return the main chapter a deep dive belongs to."""
    parent = None
    for chapter in CHAPTERS:
        if chapter.slug == slug:
            break
        if chapter.kind == "main":
            parent = chapter
    if parent is None:
        raise ValueError(f"chapter {slug!r} has no main chapter before it")
    return parent


def deep_dives(slug: str) -> list[Chapter]:
    """Return the deep dives that belong to a main chapter."""
    return [
        chapter
        for chapter in CHAPTERS
        if chapter.kind == "deep-dive" and parent_chapter(chapter.slug).slug == slug
    ]


def nav_markdown(slug: str) -> str:
    """Build the navigation bar for one page as markdown text."""
    chapter = find_chapter(slug)
    home = f"[Home]({HOME_SLUG}.html)"
    path = main_path()

    if chapter.slug == HOME_SLUG:
        return f"**Start here:** {chapter_link(path[0])} →"

    if chapter.kind == "deep-dive":
        parent = parent_chapter(slug)
        return f"{home} · **Deep dive** · ↩ Back to {chapter_link(parent)}"

    position = path.index(chapter)
    parts = [home]
    if position > 0:
        parts.append(f"← {chapter_link(path[position - 1])}")
    if position < len(path) - 1:
        parts.append(f"{chapter_link(path[position + 1])} →")
    bar = " · ".join(parts)

    dives = deep_dives(slug)
    if dives:
        bar += "\n\nDeep dives: " + " · ".join(chapter_link(dive) for dive in dives)
    return bar


def toc_markdown() -> str:
    """Build the table of contents for the home page as markdown text."""
    lines = []
    for number, chapter in enumerate(main_path(), start=1):
        lines.append(f"{number}. {chapter_link(chapter)}")
        for dive in deep_dives(chapter.slug):
            lines.append(f"    - Deep dive: {chapter_link(dive)}")
    return "\n".join(lines)


def nav(slug: str):
    """Return the navigation bar for a page, ready to display in a cell."""
    return mo.md(nav_markdown(slug))


def toc():
    """Return the linked table of contents, ready to display in a cell."""
    return mo.md(toc_markdown())
