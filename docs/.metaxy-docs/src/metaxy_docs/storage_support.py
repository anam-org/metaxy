"""Tables of the storages each compute engine supports, derived from the engines' default IO handlers.

An engine page declares an `engine-storages` block with the import path of its engine, and a storage page
declares a `storage-engines` block with the import path of its storage. Each table lists the counterparts
documented on the other pages, with the default IO handler that connects them.
"""

from __future__ import annotations

import importlib
import os
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from metaxy.metadata_store.compute_engine import ComputeEngine
from metaxy.metadata_store.io_handler import IOHandler
from metaxy.metadata_store.storage_config import StorageConfig

ENGINE_KIND = "engine-storages"
STORAGE_KIND = "storage-engines"


def _import(path: str) -> Any:
    module_path, name = path.rsplit(".", 1)
    return getattr(importlib.import_module(module_path), name)


def find_handler(engine_cls: type[ComputeEngine[Any]], storage_cls: type[StorageConfig]) -> IOHandler[Any, Any] | None:
    """The first default handler of `engine_cls` that can handle `storage_cls`."""
    # Default handlers do not depend on the engine's or the storage's settings, so neither is initialized.
    handlers = engine_cls.__new__(engine_cls)._create_default_handlers()
    storage = storage_cls.model_construct()
    return next((handler for handler in handlers if handler.can_handle(storage)), None)


def _table(
    header: str,
    page: Path,
    documented: dict[str, Path],
    handler_for: Callable[[Any], IOHandler[Any, Any] | None],
    empty: str,
) -> str:
    rows: list[str] = []
    for path, target in sorted(documented.items(), key=lambda item: item[1]):
        cls = _import(path)
        handler = handler_for(cls)
        if handler is None:
            continue
        handler_cls = type(handler)
        rows.append(
            f"| [`{cls.__name__}`]({os.path.relpath(target, page.parent)}) "
            f"| [`{handler_cls.__name__}`][{handler_cls.__module__}.{handler_cls.__qualname__}] |"
        )
    if not rows:
        return empty
    return "\n".join([f"| {header} | IO Handler |", "| --- | --- |", *rows])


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
        engine_cls = _import(engine)
        return _table(
            "Storage",
            page,
            self.storages,
            lambda storage_cls: find_handler(engine_cls, storage_cls),
            "The engine does not support external storage.",
        )

    def render_storage(self, page: Path, storage: str) -> str:
        storage_cls = _import(storage)
        return _table(
            "Compute Engine",
            page,
            self.engines,
            lambda engine_cls: find_handler(engine_cls, storage_cls),
            "No compute engine supports this storage.",
        )
