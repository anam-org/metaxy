"""Tables of the storages each query engine supports, derived from the engines' default connectors.

An engine page declares an `engine-storages` block with the import path of its engine, and a storage page
declares a `storage-engines` block with the import path of its storage. Each table lists the counterparts
documented on the other pages, with the default connector that connects them. A block renders as a whole section,
which is empty when there is nothing to list.
"""

from __future__ import annotations

import importlib
import os
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from metaxy.metadata_store.connector import Connector, ReadOnlyConnector
from metaxy.metadata_store.query_engine import QueryEngine
from metaxy.metadata_store.storage import Storage

ENGINE_KIND = "engine-storages"
STORAGE_KIND = "storage-engines"


def _import(path: str) -> Any:
    module_path, name = path.rsplit(".", 1)
    return getattr(importlib.import_module(module_path), name)


def _uninitialized(engine_cls: type[QueryEngine[Any]]) -> QueryEngine[Any]:
    # The default connectors and the native storage do not depend on the engine's settings.
    return engine_cls.__new__(engine_cls)


def find_connector(
    engine_cls: type[QueryEngine[Any]], storage_cls: type[Storage]
) -> ReadOnlyConnector[Any, Any, Any] | None:
    """The first default connector of `engine_cls` that supports `storage_cls`."""
    connectors = _uninitialized(engine_cls)._create_default_connectors()
    storage = storage_cls.model_construct()
    return next((connector for connector in connectors if connector.supports(storage)), None)


def _table(
    header: str,
    page: Path,
    documented: dict[str, Path],
    connector_for: Callable[[Any], ReadOnlyConnector[Any, Any, Any] | None],
) -> str:
    rows: list[str] = []
    for path, target in sorted(documented.items(), key=lambda item: item[1]):
        cls = _import(path)
        connector = connector_for(cls)
        if connector is None:
            continue
        connector_cls = type(connector)
        access = "read and write" if isinstance(connector, Connector) else "read only"
        rows.append(
            f"| [`{cls.__name__}`]({os.path.relpath(target, page.parent)}) "
            f"| [`{connector_cls.__name__}`][{connector_cls.__module__}.{connector_cls.__qualname__}] | {access} |"
        )
    if not rows:
        return ""
    return "\n".join([f"| {header} | Connector | Access |", "| --- | --- | --- |", *rows])


@dataclass
class StorageSupport:
    """The engines and storages documented in the docs, by import path, with the page of each."""

    engines: dict[str, Path] = field(default_factory=dict)
    storages: dict[str, Path] = field(default_factory=dict)

    def register(self, page: Path, spec: dict[str, Any]) -> None:
        if spec["kind"] == ENGINE_KIND:
            self.engines[spec["engine"]] = page
        elif spec["kind"] == STORAGE_KIND:
            self.storages[spec["storage"]] = page

    def render_engine(self, page: Path, engine: str) -> str:
        """A section with the documented storages that `engine` supports, or nothing if it supports none."""
        engine_cls = _import(engine)
        table = _table("Storage", page, self.storages, lambda storage_cls: find_connector(engine_cls, storage_cls))
        if not table:
            return ""
        intro = (
            "Besides its native storage, the engine supports the following external storages"
            if _uninitialized(engine_cls).native_storage() is not None
            else "The engine supports the following storages"
        )
        return f"## Supported Storage Formats\n\n{intro} with its default [connectors](./connectors.md):\n\n{table}"

    def render_storage(self, page: Path, storage: str) -> str:
        """A section with the documented query engines that support `storage`, or nothing if none does."""
        storage_cls = _import(storage)
        table = _table("Query Engine", page, self.engines, lambda engine_cls: find_connector(engine_cls, storage_cls))
        if not table:
            return ""
        return f"## Compatible Query Engines\n\nThe following query engines support this storage:\n\n{table}"
