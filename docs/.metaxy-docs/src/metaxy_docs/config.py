"""Rendering of Metaxy configuration reference documentation."""

from __future__ import annotations

import importlib
import inspect
import sys
from typing import Any

from griffe import Docstring, DocstringSectionKind
from pydantic import BaseModel
from pydantic.fields import FieldInfo
from pydantic_core import PydanticUndefined

from metaxy_docs.config_generator import (
    extract_field_info,
    generate_field_doc,
    generate_field_tabs,
)


def render_config(params: dict[str, Any]) -> str:
    """Render the reference of a configuration class.

    The output has a class docstring block (via mkdocstrings) and, for each top-level field,
    an attribute block followed by TOML, pyproject.toml and environment variable example tabs.

    A class that is not a Pydantic model is a store component (a compute engine or an IO handler)
    configured with its constructor arguments, see `render_constructor_config`.
    """
    class_path = params.get("class")
    if not class_path:
        msg = "Missing required parameter: class"
        raise ValueError(msg)

    header_level = params.get("header_level", 3)
    exclude_fields = _parse_list(params.get("exclude_fields", []))
    path_prefix = _parse_path_prefix(params.get("path_prefix", []))

    # Import the config class
    module_path, class_name = class_path.rsplit(".", 1)
    module = importlib.import_module(module_path)
    config_class = getattr(module, class_name)

    if not issubclass(config_class, BaseModel):
        return render_constructor_config(config_class, class_path, path_prefix, header_level, exclude_fields)

    # Extract env_prefix from model_config
    model_config = getattr(config_class, "model_config", {})
    if isinstance(model_config, dict):
        env_prefix = model_config.get("env_prefix") or "METAXY_"
        env_nested_delimiter = model_config.get("env_nested_delimiter") or "__"
    else:
        env_prefix = getattr(model_config, "env_prefix", None) or "METAXY_"
        env_nested_delimiter = getattr(model_config, "env_nested_delimiter", None) or "__"

    # Extract and filter fields (top-level only)
    fields = extract_field_info(config_class)
    top_level = [f for f in _filter_fields(fields, exclude_fields) if len(f["path"]) == 1]

    parts: list[str] = []

    # Class docstring via mkdocstrings (no members — fields rendered individually below)
    parts.append(
        f"::: {class_path}\n"
        f"    options:\n"
        f"        heading_level: {header_level}\n"
        f"        show_root_heading: false\n"
        f"        show_source: false\n"
        f"        show_bases: false\n"
        f"        show_signature: false\n"
        f"        members: false\n"
        f"\n"
    )

    # Per-attribute: mkdocstrings block + TOML tabs
    field_heading_level = header_level + 1
    for field in top_level:
        if field["is_discriminator"]:
            continue

        attr_path = f"{class_path}.{field['name']}"

        # mkdocstrings block for this attribute (griffe-pydantic handles rendering)
        parts.append(
            f"::: {attr_path}\n"
            f"    options:\n"
            f"        heading_level: {field_heading_level}\n"
            f"        show_root_heading: true\n"
            f"        show_root_full_path: false\n"
            f"        show_source: false\n"
            f"\n"
        )

        # Append TOML/env tabs (skip for nested model fields)
        if not field["is_nested"]:
            tabs = generate_field_tabs(field, path_prefix, env_prefix, env_nested_delimiter)
            if tabs:
                parts.append(tabs)
                parts.append("")

    return "\n".join(parts)


def render_constructor_config(
    component_class: type,
    class_path: str,
    path_prefix: list[str],
    header_level: int,
    exclude_fields: list[str],
) -> str:
    """Render the reference of a store component configured with its constructor arguments.

    The output has a class docstring block (via mkdocstrings) without its parameters and, for
    each argument, its description followed by TOML, pyproject.toml and environment variable
    example tabs. Arguments are described by the `Args` sections of the class and `__init__` docstrings.
    The `handlers` argument of compute engines is left out: handlers have their own
    `stores.<name>.handlers` configuration. IO handlers are entries of that array of tables,
    so their examples select the handler by its `type`.
    """
    from metaxy.metadata_store.io_handler import IOReader

    init = component_class.__init__  # ty: ignore[unresolved-attribute]
    namespace = vars(sys.modules[init.__module__])
    descriptions = {
        parameter.name: parameter.description
        for doc in (component_class.__doc__, init.__doc__)
        if doc
        for section in Docstring(inspect.cleandoc(doc)).parse("google")
        if section.kind is DocstringSectionKind.parameters
        for parameter in section.value
    }
    component_type = class_path if issubclass(component_class, IOReader) else None

    parts = [
        f"::: {class_path}\n"
        f"    options:\n"
        f"        heading_level: {header_level}\n"
        f"        members: false\n"
        f"        show_docstring_parameters: false\n"
    ]
    for parameter in list(inspect.signature(init).parameters.values())[1:]:
        if parameter.name in {"handlers", *exclude_fields}:
            continue
        required = parameter.default is inspect.Parameter.empty
        annotation = (
            eval(parameter.annotation, namespace)  # noqa: S307
            if isinstance(parameter.annotation, str)
            else parameter.annotation
        )
        field = {
            "name": parameter.name,
            "path": [parameter.name],
            "field_info": FieldInfo(
                annotation=annotation, default=PydanticUndefined if required else parameter.default
            ),
            "default": None if required else parameter.default,
            "type": parameter.annotation if isinstance(parameter.annotation, str) else None,
            "description": descriptions.get(parameter.name, ""),
            "required": required,
            "is_nested": False,
        }
        parts.append(
            generate_field_doc(
                field,
                path_prefix,
                header_level=header_level + 1,
                class_path=class_path,
                component_type=component_type,
            )
        )
    return "\n".join(parts)


def _parse_path_prefix(value: Any) -> list[str]:
    """Parse path_prefix from directive params."""
    if isinstance(value, list):
        return value
    if isinstance(value, str):
        if "," in value:
            return [p.strip() for p in value.split(",")]
        if "." in value:
            return [p.strip() for p in value.split(".")]
        return [value]
    return []


def _filter_fields(
    fields: list[dict[str, Any]],
    exclude_fields: list[str],
) -> list[dict[str, Any]]:
    """Filter out excluded and internal fields."""
    return [
        f
        for f in fields
        if f["name"] != "ext" and f["name"] not in exclude_fields and not f.get("hide_from_docs", False)
    ]


def _parse_list(value: Any) -> list[str]:
    """Parse a list parameter from string or list input."""
    if isinstance(value, list):
        return value
    if isinstance(value, str):
        return [f.strip() for f in value.split(",")]
    return []
