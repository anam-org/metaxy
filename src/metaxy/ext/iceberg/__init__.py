"""[Apache Iceberg](https://iceberg.apache.org/) table storage."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, NewType

from pydantic import AfterValidator

from metaxy._decorators import public
from metaxy.metadata_store.storage_config import StorageConfig
from metaxy.metadata_store.table_ref import TableRef
from metaxy.metadata_store.utils import is_local_path, normalize_location, sanitize_uri
from metaxy.models.types import FeatureKey

if TYPE_CHECKING:
    from pyiceberg.catalog import Catalog


TableIdentifier = NewType("TableIdentifier", tuple[str, str])
"""A ``(namespace, table_name)`` pair used by PyIceberg to locate a table within a catalog."""


@public
class IcebergStorageConfig(StorageConfig):
    """Storage configuration for Apache Iceberg tables in the warehouse at `location`.

    Local paths are resolved to absolute paths.

    Attributes:
        namespace: Iceberg namespace for feature tables.
        catalog_name: Name of the PyIceberg catalog instance.
        catalog_properties: Properties passed to `pyiceberg.catalog.load_catalog`.
            Defaults to a SQLite catalog inside the warehouse.
        auto_create_namespace: Create the namespace on first write if missing.
    """

    location: Annotated[str, AfterValidator(normalize_location)]
    namespace: str = "metaxy"
    catalog_name: str = "metaxy"
    catalog_properties: dict[str, str] | None = None
    auto_create_namespace: bool = True

    def resolve(self, key: FeatureKey) -> IcebergTableIdentifier:
        return IcebergTableIdentifier(storage=self, table_name=key.table_name)

    def display(self) -> str:
        return sanitize_uri(self.location)

    def load_catalog(self) -> Catalog:
        """Load the PyIceberg catalog of this storage."""
        from pyiceberg.catalog import load_catalog

        if is_local_path(self.location):
            Path(self.location).mkdir(parents=True, exist_ok=True)
        return load_catalog(
            self.catalog_name,
            **(
                self.catalog_properties
                or {
                    "type": "sql",
                    "uri": f"sqlite:///{self.location}/catalog.db",
                    "warehouse": f"file://{self.location}",
                }
            ),
        )


@public
@dataclass(frozen=True, slots=True)
class IcebergTableIdentifier(TableRef):
    """Identifies an Iceberg table by its storage and name."""

    storage: IcebergStorageConfig
    table_name: str

    @property
    def identifier(self) -> TableIdentifier:
        return TableIdentifier((self.storage.namespace, self.table_name))

    def table_parts(self) -> tuple[str, ...]:
        return self.identifier


__all__ = ["IcebergStorageConfig", "IcebergTableIdentifier", "TableIdentifier"]
