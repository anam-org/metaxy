"""Griffe extension that documents the constructor arguments of store components as attributes.

Compute engines and IO handlers are configured with their constructor arguments, which have no
documentation objects of their own. The extension adds an attribute for each argument that is
described in the `Args` section of the class or `__init__` docstring, so per-argument `:::`
blocks render them like the fields of Pydantic configs: with their annotation, default and
description.
"""

from __future__ import annotations

import griffe

_COMPONENT_BASES = frozenset(
    {
        "metaxy.metadata_store.compute_engine.ComputeEngine",
        "metaxy.metadata_store.io_handler.IOReader",
    }
)


class ConstructorArgumentsExtension(griffe.Extension):
    """Add an attribute for each documented constructor argument of compute engines and IO handlers."""

    def on_package(self, *, pkg: griffe.Module, **kwargs: object) -> None:
        self._process_module(pkg)

    def _process_module(self, module: griffe.Module) -> None:
        for member in module.members.values():
            if isinstance(member, griffe.Module):
                self._process_module(member)
            elif isinstance(member, griffe.Class) and _is_component(member):
                _add_argument_attributes(member)


def _is_component(cls: griffe.Class) -> bool:
    try:
        return any(base.path in _COMPONENT_BASES for base in cls.mro())
    except (griffe.AliasResolutionError, griffe.CyclicAliasError, ValueError):
        return False


def _add_argument_attributes(cls: griffe.Class) -> None:
    init = cls.members.get("__init__")
    descriptions = {
        parameter.name: parameter.description
        for owner in (cls, init)
        if owner is not None and owner.docstring is not None
        for section in owner.docstring.parse("google")
        if section.kind is griffe.DocstringSectionKind.parameters
        for parameter in section.value
    }
    for parameter in cls.parameters:
        if parameter.name not in descriptions:
            continue
        attribute = griffe.Attribute(
            parameter.name,
            lineno=cls.lineno,
            endlineno=cls.lineno,
            value=parameter.default,
            annotation=parameter.annotation,
        )
        attribute.docstring = griffe.Docstring(descriptions[parameter.name], parent=attribute)
        cls.set_member(parameter.name, attribute)
