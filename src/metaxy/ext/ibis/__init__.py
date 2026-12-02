"""SQL table storage in the database of an Ibis compute engine."""

from __future__ import annotations

from pydantic import Field

from metaxy._decorators import public
from metaxy.metadata_store.storage_config import StorageConfig
from metaxy.metadata_store.table_ref import SQLTableIdentifier
from metaxy.models.types import FeatureKey


@public
class IbisStorageConfig(StorageConfig):
    """Storage configuration for SQL tables in the database of an Ibis compute engine."""

    database: str | None = Field(
        default=None,
        description="Dotted `catalog.schema` path (or only a schema) that holds the tables. "
        "If not set, the default of the connection is used.",
    )

    def resolve(self, key: FeatureKey) -> SQLTableIdentifier:
        return SQLTableIdentifier(table_name=key.table_name, database=self.database)

    def display(self) -> str:
        return f"{self.database or 'default'}.*"


__all__ = ["IbisStorageConfig"]
