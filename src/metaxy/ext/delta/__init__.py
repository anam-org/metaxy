"""[Delta Lake](https://delta.io/) table storage."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import AfterValidator, Field

from metaxy._decorators import public
from metaxy.metadata_store.storage_config import StorageConfig
from metaxy.metadata_store.table_ref import TableRef
from metaxy.metadata_store.utils import normalize_location, sanitize_uri
from metaxy.models.types import FeatureKey


@public
@dataclass(frozen=True, slots=True)
class DeltaTableIdentifier(TableRef):
    """Identifies a Delta Lake table by its URI."""

    uri: str | Path
    storage_options: dict[str, Any] = field(default_factory=dict, hash=False)
    write_options: dict[str, Any] = field(default_factory=dict, hash=False)

    def table_parts(self) -> tuple[str, ...]:
        return (str(self.uri),)


@public
class DeltaStorageConfig(StorageConfig):
    """Storage configuration for Delta Lake tables under `location`.

    Local paths are resolved to absolute paths.

    Attributes:
        layout: `"nested"` stores each feature in a directory per key part, `"flat"` in one directory per feature.
        storage_options: Storage backend options passed to delta-rs.
        write_options: Options passed to [`deltalake.write_deltalake`][deltalake.write_deltalake].
    """

    location: Annotated[str, AfterValidator(normalize_location)]
    layout: Literal["flat", "nested"] = "nested"
    storage_options: dict[str, Any] = Field(default_factory=dict)
    write_options: dict[str, Any] = Field(default_factory=dict)

    def resolve(self, key: FeatureKey) -> DeltaTableIdentifier:
        table_path = "/".join(part for part in key.parts if part) if self.layout == "nested" else key.table_name
        return DeltaTableIdentifier(
            uri=f"{self.location}/{table_path}.delta",
            storage_options=self.storage_options,
            write_options=self.write_options,
        )

    def display(self) -> str:
        return sanitize_uri(self.location)


__all__ = ["DeltaStorageConfig", "DeltaTableIdentifier"]
