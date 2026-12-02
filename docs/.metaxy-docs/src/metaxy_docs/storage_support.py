"""Tables of the storages each compute engine supports, derived from the engines' default IO handlers.

An engine page declares an `engine-storages` block with the import path of its engine, and a storage page
declares a `storage-engines` block with the import path of its storage. Each table lists the counterparts
documented on the other pages, with the default IO handler that connects them. A block renders as a whole section,
which is empty when there is nothing to list.
"""

from __future__ import annotations

import importlib
import os
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from metaxy.metadata_store.compute_engine import ComputeEngine
from metaxy.metadata_store.io_handler import IOHandler, IOReader
from metaxy.metadata_store.storage_config import StorageConfig

ENGINE_KIND = "engine-storages"
STORAGE_KIND = "storage-engines"


def _import(path: str) -> Any:
    module_path, name = path.rsplit(".", 1)
    return getattr(importlib.import_module(module_path), name)


def _uninitialized(engine_cls: type[ComputeEngine[Any]]) -> ComputeEngine[Any]:
    # The default handlers and the native storage do not depend on the engine's settings.
    return engine_cls.__new__(engine_cls)


def find_handler(
    engine_cls: type[ComputeEngine[Any]], storage_cls: type[StorageConfig]
) -> IOReader[Any, Any, Any] | None:
    """The first default handler of `engine_cls` that can handle `storage_cls`."""
    handlers = _uninitialized(engine_cls)._create_default_handlers()
    storage = storage_cls.model_construct()
    return next((handler for handler in handlers if handler.can_handle(storage)), None)


def _table(
    header: str,
    page: Path,
    documented: dict[str, Path],
    handler_for: Callable[[Any], IOReader[Any, Any, Any] | None],
) -> str:
    rows: list[str] = []
    for path, target in sorted(documented.items(), key=lambda item: item[1]):
        cls = _import(path)
        handler = handler_for(cls)
        if handler is None:
            continue
        handler_cls = type(handler)
        access = "read and write" if isinstance(handler, IOHandler) else "read only"
        rows.append(
            f"| [`{cls.__name__}`]({os.path.relpath(target, page.parent)}) "
            f"| [`{handler_cls.__name__}`][{handler_cls.__module__}.{handler_cls.__qualname__}] | {access} |"
        )
    if not rows:
        return ""
    return "\n".join([f"| {header} | IO Handler | Access |", "| --- | --- | --- |", *rows])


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
        table = _table("Storage", page, self.storages, lambda storage_cls: find_handler(engine_cls, storage_cls))
        if not table:
            return ""
        intro = (
            "Besides its native storage, the engine supports the following external storages"
            if _uninitialized(engine_cls).native_storage() is not None
            else "The engine supports the following storages"
        )
        return f"## Supported Storage Formats\n\n{intro} with its default [IO handlers](./io-handlers.md):\n\n{table}"

    def render_storage(self, page: Path, storage: str) -> str:
        """A section with the documented compute engines that support `storage`, or nothing if none does."""
        storage_cls = _import(storage)
        table = _table("Compute Engine", page, self.engines, lambda engine_cls: find_handler(engine_cls, storage_cls))
        if not table:
            return ""
        return f"## Compatible Compute Engines\n\nThe following compute engines support this storage:\n\n{table}"
