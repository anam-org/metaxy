"""[LanceDB](https://lancedb.github.io/lancedb/) database storage."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Annotated, Any

from pydantic import AfterValidator, Field

from metaxy._decorators import public
from metaxy.metadata_store.storage_config import StorageConfig
from metaxy.metadata_store.table_ref import TableRef
from metaxy.metadata_store.utils import normalize_location, sanitize_uri
from metaxy.models.types import FeatureKey


@public
@dataclass(frozen=True, slots=True)
class LanceDBTableIdentifier(TableRef):
    """Identifies the table `table_name` in the LanceDB database at `database`.

    `connect_kwargs` are the arguments to connect to the database.
    """

    table_name: str
    database: str
    connect_kwargs: dict[str, Any] = field(default_factory=dict, hash=False)

    def table_parts(self) -> tuple[str, ...]:
        return (self.database, self.table_name)


@public
class LanceDBStorageConfig(StorageConfig):
    """Storage configuration for a [LanceDB](https://lancedb.github.io/lancedb/) database at `location`.

    Unlike [`LanceStorageConfig`][metaxy.ext.lance.LanceStorageConfig], the database can be
    a LanceDB Cloud or Enterprise database (`db://...`), so it is only accessible through the LanceDB client.

    Example:
        ```toml title="metaxy.toml"
        [stores.dev.engine]
        type = "metaxy.ext.polars.engine.PolarsEngine"

        [stores.dev.storage]
        type = "metaxy.ext.lancedb.LanceDBStorageConfig"
        location = "/path/to/featuregraph"
        ```
    """

    location: Annotated[str, AfterValidator(normalize_location)] = Field(
        description="Directory, object store URI or `db://` URI of the LanceDB database."
    )
    connect_kwargs: dict[str, Any] = Field(
        default_factory=dict, description="Extra keyword arguments passed to `lancedb.connect`."
    )

    def resolve(self, key: FeatureKey) -> LanceDBTableIdentifier:
        return LanceDBTableIdentifier(
            table_name=key.table_name,
            database=self.location,
            connect_kwargs=dict(self.connect_kwargs),
        )

    def display(self) -> str:
        return sanitize_uri(self.location)


__all__ = ["LanceDBStorageConfig", "LanceDBTableIdentifier"]
