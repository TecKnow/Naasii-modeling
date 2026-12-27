"""Contract tests for naasii.site."""

from pathlib import Path

import pytest

from naasii.site import (
    CHAPTERS,
    deep_dives,
    nav_markdown,
    parent_chapter,
    toc_markdown,
)

NOTEBOOK_DIR = Path(__file__).resolve().parents[1] / "notebooks"


def test_chapter_slugs_are_unique():
    slugs = [chapter.slug for chapter in CHAPTERS]

    assert len(slugs) == len(set(slugs))


def test_chapter_kinds_are_known():
    assert {chapter.kind for chapter in CHAPTERS} <= {"main", "deep-dive"}


def test_every_notebook_is_listed_as_a_chapter():
    slugs = {chapter.slug for chapter in CHAPTERS}
    notebook_slugs = {path.stem for path in NOTEBOOK_DIR.glob("*.py")}

    assert notebook_slugs <= slugs


def test_deep_dive_belongs_to_preceding_main_chapter():
    assert parent_chapter("chi-squared").slug == "fair-dice"
    assert parent_chapter("counting").slug == "sets"
    assert [dive.slug for dive in deep_dives("sets")] == ["counting"]


def test_main_nav_skips_deep_dives():
    bar = nav_markdown("dice-totals")

    assert "(index.html)" in bar
    assert "(fair-dice.html)" in bar
    assert "(sets.html)" in bar
    assert "chi-squared.html" not in bar


def test_main_nav_lists_its_deep_dives():
    assert "(chi-squared.html)" in nav_markdown("fair-dice")


def test_deep_dive_nav_links_back_to_parent():
    bar = nav_markdown("counting")

    assert "(sets.html)" in bar
    assert "(index.html)" in bar


def test_home_nav_points_to_first_chapter():
    assert "(fair-dice.html)" in nav_markdown("index")


def test_toc_links_every_chapter_except_home():
    contents = toc_markdown()

    for chapter in CHAPTERS:
        if chapter.slug != "index":
            assert f"({chapter.slug}.html)" in contents


def test_nav_rejects_unknown_slug():
    with pytest.raises(ValueError):
        nav_markdown("no-such-chapter")
