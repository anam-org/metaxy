"""ClickHouse metadata store — thin wrapper that composes ClickHouseEngine + IbisStorageConfig."""

from __future__ import annotations

from typing import Any

from metaxy._decorators import public
from metaxy.ext.ibis.engine import IbisStorageConfig
from metaxy.ext.ibis.metadata_store import IbisMetadataStoreConfig
from metaxy.metadata_store.base import MetadataStore


@public
class ClickHouseMetadataStoreConfig(IbisMetadataStoreConfig):
    """Configuration for ClickHouseMetadataStore.

    Example:
        ```toml title="metaxy.toml"
        [stores.dev]
        type = "metaxy.ext.clickhouse.ClickHouseMetadataStore"

        [stores.dev.config]
        connection_string = "clickhouse://localhost:8443/default"
        hash_algorithm = "xxhash64"
        ```
    """


@public
class ClickHouseMetadataStore(MetadataStore):
    """[ClickHouse](https://clickhouse.com/) metadata store using [Ibis](https://ibis-project.org/) backend.

    Example: Connection String
        ```py
        store = ClickHouseMetadataStore("clickhouse://localhost:8443/default")
        ```

    Example: Connection Parameters
        ```py
        store = ClickHouseMetadataStore(
            connection_params={
                "host": "localhost",
                "port": 8443,
                "database": "default",
            },
            hash_algorithm=HashAlgorithm.XXHASH64,
        )
        ```
    """

    def __init__(
        self,
        connection_string: str | None = None,
        *,
        connection_params: dict[str, Any] | None = None,
        fallback_stores: list[MetadataStore] | None = None,
        table_prefix: str | None = None,
        **kwargs: Any,
    ) -> None:
        from metaxy.ext.clickhouse.engine import ClickHouseEngine

        super().__init__(
            engine=ClickHouseEngine(connection_string=connection_string, connection_params=connection_params),
            storage=IbisStorageConfig(location=connection_string or "clickhouse", table_prefix=table_prefix or ""),
            fallback_stores=fallback_stores,
            **kwargs,
        )

    @classmethod
    def config_model(cls) -> type[ClickHouseMetadataStoreConfig]:
        return ClickHouseMetadataStoreConfig
