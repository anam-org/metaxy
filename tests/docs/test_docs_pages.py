"""Checks of the documentation pages that the site generator does not do."""

from __future__ import annotations

import re
from pathlib import Path

import griffe
import pytest

DOCS_DIR = Path("docs")

# mkdocstrings blocks such as `::: metaxy.SomeClass`
MKDOCSTRINGS_PATTERN = re.compile(r"^::: (metaxy[\w.]*)$", re.MULTILINE)

# Glossary abbreviations with a link: `*[term]: Description | /path/to/page`
GLOSSARY_LINK_PATTERN = re.compile(r"^\*\[.*?\]:.*\|\s*(.+)$", re.MULTILINE)

PUBLIC_DECORATORS = frozenset({"metaxy._decorators.public", "metaxy._decorators.experimental"})


def _pages() -> list[Path]:
    """Hand-written pages and generated blocks, which both contain mkdocstrings blocks."""
    return sorted(
        page
        for page in DOCS_DIR.rglob("*.md")
        if not any(part.startswith(".") for part in page.relative_to(DOCS_DIR).parts[:-1])
        or page.is_relative_to(DOCS_DIR / ".generated")
    )


def _documented_identifiers() -> list[str]:
    return sorted({match for page in _pages() for match in MKDOCSTRINGS_PATTERN.findall(page.read_text())})


@pytest.fixture(scope="module")
def griffe_modules() -> griffe.ModulesCollection:
    loader = griffe.GriffeLoader(search_paths=["src"])
    loader.load("metaxy")
    return loader.modules_collection


@pytest.mark.parametrize("identifier", _documented_identifiers())
def test_documented_api_is_public(identifier: str, griffe_modules: griffe.ModulesCollection) -> None:
    """Each object that the docs render with mkdocstrings has the `@public` or `@experimental` decorator.

    Modules and attributes have no decorators and are always allowed.
    """
    obj = griffe_modules[identifier]
    decorators = getattr(obj, "decorators", None)
    if isinstance(obj, griffe.Module) or decorators is None:
        return
    assert {decorator.callable_path for decorator in decorators} & PUBLIC_DECORATORS, (
        f"{identifier} is documented but has no @public decorator from metaxy._decorators"
    )


def test_glossary_links_resolve() -> None:
    pages = {page.relative_to(DOCS_DIR).with_suffix("").as_posix() for page in DOCS_DIR.rglob("*.md")}
    pages |= {page.removesuffix("/index") for page in pages if page.endswith("/index")}
    targets = {
        link.split("#")[0].strip("/") for link in GLOSSARY_LINK_PATTERN.findall((DOCS_DIR / ".glossary.md").read_text())
    }
    assert sorted(target for target in targets if target and target not in pages) == []
