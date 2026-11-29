"""PostgreSQL metadata store — thin wrapper that composes PostgreSQLEngine + PostgreSQLSQLHandler."""

from __future__ import annotations

from typing import Any

from pydantic import Field

from metaxy._decorators import experimental, public
from metaxy.ext.ibis.engine import IbisStorageConfig
from metaxy.ext.ibis.metadata_store import IbisMetadataStoreConfig
from metaxy.metadata_store.base import MetadataStore


@public
@experimental
class PostgreSQLMetadataStoreConfig(IbisMetadataStoreConfig):
    """Configuration for PostgreSQLMetadataStore.

    Inherits connection_string, connection_params, table_prefix, auto_create_tables from IbisMetadataStoreConfig.
    """

    auto_cast_struct_for_jsonb: bool = Field(
        default=True,
        description="Whether to encode/decode Struct columns to/from JSON on writes/reads. Metaxy system columns are always converted.",
    )


@public
@experimental
class PostgreSQLMetadataStore(MetadataStore):
    """PostgreSQL metadata store factory.

    Composes a ``PostgreSQLEngine`` with a native PostgreSQL storage.

    Example:
        <!-- skip next -->
        ```python
        from metaxy.ext.postgresql import PostgreSQLMetadataStore

        store = PostgreSQLMetadataStore(connection_string="postgresql://user:pass@localhost:5432/metaxy")

        with store:
            increment = store.resolve_update(MyFeature)
            store.write(MyFeature, increment.added)
        ```
    """

    def __init__(
        self,
        connection_string: str | None = None,
        *,
        connection_params: dict[str, Any] | None = None,
        fallback_stores: list[MetadataStore] | None = None,
        auto_cast_struct_for_jsonb: bool = True,
        table_prefix: str | None = None,
        **kwargs: Any,
    ) -> None:
        from metaxy.ext.postgresql.engine import PostgreSQLEngine
        from metaxy.ext.postgresql.handlers.native import PostgreSQLSQLHandler

        super().__init__(
            engine=PostgreSQLEngine(
                connection_string=connection_string,
                connection_params=connection_params,
                handlers=[PostgreSQLSQLHandler(auto_cast_struct_for_jsonb=auto_cast_struct_for_jsonb)],
            ),
            storage=IbisStorageConfig(table_prefix=table_prefix or ""),
            fallback_stores=fallback_stores,
            **kwargs,
        )

    @classmethod
    def config_model(cls) -> type[PostgreSQLMetadataStoreConfig]:
        return PostgreSQLMetadataStoreConfig
