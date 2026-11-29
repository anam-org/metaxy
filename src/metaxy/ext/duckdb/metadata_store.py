"""DuckDB metadata store -- thin wrapper that composes DuckDBEngine + IbisStorageConfig."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pydantic import Field

from metaxy._decorators import public
from metaxy.ext.duckdb.engine import DuckDBEngine, ExtensionSpec
from metaxy.ext.duckdb.handlers.ducklake import DuckLakeConfig, DuckLakeStorageConfig
from metaxy.ext.ibis.engine import IbisStorageConfig
from metaxy.ext.ibis.metadata_store import IbisMetadataStoreConfig
from metaxy.metadata_store.base import MetadataStore


@public
class DuckDBMetadataStoreConfig(IbisMetadataStoreConfig):
    """Configuration for DuckDBMetadataStore.

    Example:
        ```toml title="metaxy.toml"
        [stores.dev]
        type = "metaxy.ext.duckdb.DuckDBMetadataStore"

        [stores.dev.config]
        database = "metadata.db"
        hash_algorithm = "xxhash64"
        ```
    """

    database: str | Path = Field(
        description="Database path (:memory:, file path, or md:database).",
    )
    config: dict[str, str] | None = Field(
        default=None,
        description="DuckDB configuration settings (e.g., {'threads': '4'}).",
    )
    extensions: Sequence[str | ExtensionSpec] | None = Field(
        default=None,
        description="DuckDB extensions to install and load on open. If only a string is provided, the `core` repository is assumed.",
    )
    ducklake: DuckLakeConfig | None = Field(
        default=None,
        description="DuckLake attachment configuration. Learn more [here](/integrations/metadata-stores/storage/ducklake.md).",
    )


@public
class DuckDBMetadataStore(MetadataStore):
    """[DuckDB](https://duckdb.org/) metadata store using [Ibis](https://ibis-project.org/) backend.

    Example: Local File
        ```py
        store = DuckDBMetadataStore("metadata.db")
        ```

    Example: With extensions
        ```py
        store = DuckDBMetadataStore("md:my_database", extensions=["spatial"])
        ```
    """

    def __init__(
        self,
        database: str | Path = "",
        *,
        config: dict[str, str] | None = None,
        extensions: Sequence[str | ExtensionSpec] | None = None,
        fallback_stores: list[MetadataStore] | None = None,
        ducklake: DuckLakeConfig | None = None,
        table_prefix: str | None = None,
        **kwargs: Any,
    ) -> None:
        prefix = table_prefix or ""
        storage = (
            IbisStorageConfig(location=str(database), table_prefix=prefix)
            if ducklake is None
            else DuckLakeStorageConfig(location=str(database), table_prefix=prefix, ducklake=ducklake)
        )
        super().__init__(
            engine=DuckDBEngine(database=database, config=config, extensions=extensions),
            storage=storage,
            fallback_stores=fallback_stores,
            **kwargs,
        )

    @classmethod
    def config_model(cls) -> type[DuckDBMetadataStoreConfig]:
        return DuckDBMetadataStoreConfig
