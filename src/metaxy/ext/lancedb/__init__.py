"""[LanceDB](https://lancedb.github.io/lancedb/) database storage."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Annotated, Any

from pydantic import AfterValidator, Field

from metaxy._decorators import public
from metaxy.ext.lance import LanceTableIdentifier
from metaxy.metadata_store.storage_config import StorageConfig
from metaxy.metadata_store.utils import normalize_location, sanitize_uri
from metaxy.models.types import FeatureKey


@public
@dataclass(frozen=True, slots=True)
class LanceDBTableIdentifier(LanceTableIdentifier):
    """Identifies a table in a LanceDB database, together with the arguments to connect to the database."""

    connect_kwargs: dict[str, Any] = field(default_factory=dict, hash=False)


@public
class LanceDBStorageConfig(StorageConfig):
    """Storage configuration for a [LanceDB](https://lancedb.github.io/lancedb/) database at `location`.

    Unlike [`LanceStorageConfig`][metaxy.ext.lance.LanceStorageConfig], the database can be
    a LanceDB Cloud or Enterprise database (`db://...`), so it is only accessible through the LanceDB client.

    Attributes:
        connect_kwargs: Extra keyword arguments passed to `lancedb.connect`.
    """

    location: Annotated[str, AfterValidator(normalize_location)]
    connect_kwargs: dict[str, Any] = Field(default_factory=dict)

    def resolve(self, key: FeatureKey) -> LanceDBTableIdentifier:
        return LanceDBTableIdentifier(
            uri=f"{self.location}/{key.table_name}.lance",
            table_name=key.table_name,
            database=self.location,
            connect_kwargs=dict(self.connect_kwargs),
        )

    def display(self) -> str:
        return sanitize_uri(self.location)


__all__ = ["LanceDBStorageConfig", "LanceDBTableIdentifier"]
