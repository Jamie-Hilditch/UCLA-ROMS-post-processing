"""The version is defined once, in pyproject.toml, and kept in step elsewhere."""

import pathlib
import re

import ucla_roms_post_processing as urpp

ROOT = pathlib.Path(__file__).parents[1]


def pyproject_version() -> str:
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    return re.search(r'^version = "(.+)"$', text, re.MULTILINE).group(1)


def test_dunder_version_matches_pyproject():
    assert urpp.__version__ == pyproject_version()


def test_citation_version_matches_pyproject():
    text = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
    assert (
        re.search(r"^version: (.+)$", text, re.MULTILINE).group(1)
        == pyproject_version()
    )


def test_changelog_has_an_entry_for_the_version():
    text = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    assert f"## [{pyproject_version()}]" in text
