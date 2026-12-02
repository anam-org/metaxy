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
    from metaxy_docs.griffe_constructor import ConstructorArgumentsExtension

    # The docs document constructor arguments as attributes, which this extension adds.
    loader = griffe.GriffeLoader(search_paths=["src"], extensions=griffe.load_extensions(ConstructorArgumentsExtension))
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


def _is_public(obj: griffe.Object) -> bool:
    return bool({decorator.callable_path for decorator in getattr(obj, "decorators", [])} & PUBLIC_DECORATORS)


def _resolve(modules: griffe.ModulesCollection, path: str) -> griffe.Object | None:
    head, *parts = path.split(".")
    obj: griffe.Object | griffe.Alias | None = modules.members.get(head)
    for part in parts:
        if obj is None:
            return None
        obj = (obj.final_target if isinstance(obj, griffe.Alias) else obj).members.get(part)
    return obj.final_target if isinstance(obj, griffe.Alias) else obj


def _public_surface(module: griffe.Module) -> list[griffe.Object]:
    """Public classes and functions, and the members of public classes that are not private."""
    surface: list[griffe.Object] = []
    for member in module.members.values():
        if isinstance(member, griffe.Module):
            surface.extend(_public_surface(member))
        elif isinstance(member, (griffe.Class, griffe.Function)) and _is_public(member):
            surface.append(member)
            if isinstance(member, griffe.Class):
                surface.extend(
                    sub
                    for name, sub in member.members.items()
                    if not isinstance(sub, griffe.Alias) and (not name.startswith("_") or name == "__init__")
                )
    return surface


def _referenced_paths(obj: griffe.Object) -> list[str]:
    if isinstance(obj, griffe.Function):
        exprs = [param.annotation for param in obj.parameters] + [obj.returns]
    elif isinstance(obj, griffe.Attribute):
        exprs = [obj.annotation]
    elif isinstance(obj, griffe.Class):
        exprs = list(obj.bases)
    else:
        exprs = []
    return [
        name.canonical_path
        for expr in exprs
        if isinstance(expr, griffe.Expr)
        for name in expr.iterate(flat=True)
        if isinstance(name, griffe.ExprName)
    ]


def test_public_api_references_only_public_classes(griffe_modules: griffe.ModulesCollection) -> None:
    """Annotations and base classes of public objects only reference public metaxy classes.

    Type aliases and TypeVars are followed to the classes they name, such as a TypeVar bound.
    Functions, such as validators in `Annotated` metadata, and private base classes, such as `_Key`, are allowed.
    """
    violations: set[str] = set()
    for obj in _public_surface(griffe_modules["metaxy"]):
        queue = _referenced_paths(obj)
        seen: set[str] = set()
        while queue:
            path = queue.pop()
            if path in seen or not path.startswith("metaxy."):
                continue
            seen.add(path)
            target = _resolve(griffe_modules, path)
            if isinstance(target, griffe.Attribute) and isinstance(target.value, griffe.Expr):
                queue.extend(
                    name.canonical_path for name in target.value.iterate(flat=True) if isinstance(name, griffe.ExprName)
                )
            elif isinstance(target, griffe.Class) and not target.name.startswith("_") and not _is_public(target):
                violations.add(f"{obj.path} references non-public {target.path}")
    assert not violations, "\n".join(sorted(violations))


def test_glossary_links_resolve() -> None:
    pages = {page.relative_to(DOCS_DIR).with_suffix("").as_posix() for page in DOCS_DIR.rglob("*.md")}
    pages |= {page.removesuffix("/index") for page in pages if page.endswith("/index")}
    targets = {
        link.split("#")[0].strip("/") for link in GLOSSARY_LINK_PATTERN.findall((DOCS_DIR / ".glossary.md").read_text())
    }
    assert sorted(target for target in targets if target and target not in pages) == []
