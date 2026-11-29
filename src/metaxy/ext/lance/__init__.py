"""[Lance](https://lance.org/) dataset storage, readable by the Polars and DuckDB compute engines."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Annotated

from pydantic import AfterValidator

from metaxy._decorators import public
from metaxy.metadata_store.storage_config import StorageConfig
from metaxy.metadata_store.table_ref import TableRef
from metaxy.metadata_store.utils import normalize_location, sanitize_uri
from metaxy.models.types import FeatureKey


@public
@dataclass(frozen=True, slots=True)
class LanceTableIdentifier(TableRef):
    """Identifies a Lance dataset by its URI and by its table name in the Lance database at `database`."""

    uri: str
    table_name: str
    database: str

    def table_parts(self) -> tuple[str, ...]:
        return (self.uri,)


@public
class LanceStorageConfig(StorageConfig):
    """Storage configuration for [Lance](https://lance.org/) datasets in the directory or object store at `location`.

    Each feature is stored in the dataset `{location}/{table_name}.lance`. Local paths are resolved to absolute paths.
    """

    location: Annotated[str, AfterValidator(normalize_location)]

    def resolve(self, key: FeatureKey) -> LanceTableIdentifier:
        return LanceTableIdentifier(
            uri=f"{self.location}/{key.table_name}.lance", table_name=key.table_name, database=self.location
        )

    def display(self) -> str:
        return sanitize_uri(self.location)


__all__ = ["LanceStorageConfig", "LanceTableIdentifier"]
