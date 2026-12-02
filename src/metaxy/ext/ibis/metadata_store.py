"""Ibis-based metadata store for SQL databases.

Supports any SQL database that Ibis supports:
- DuckDB, PostgreSQL, MySQL (local/embedded)
- ClickHouse, Snowflake, BigQuery (cloud analytical)
- And 20+ other backends
"""

from typing import TYPE_CHECKING, Any

from pydantic import Field

from metaxy._decorators import public
from metaxy.metadata_store.base import (
    MetadataStoreConfig,
)

if TYPE_CHECKING:
    pass


@public
class IbisMetadataStoreConfig(MetadataStoreConfig):
    """Base configuration for Ibis-backed metadata stores.

    Example:
        ```toml title="metaxy.toml"
        [stores.dev.config]
        connection_string = "postgresql://user:pass@host:5432/db"
        table_prefix = "prod_"
        ```
    """

    connection_string: str | None = Field(
        default=None,
        description="Ibis connection string (e.g., 'clickhouse://host:9000/db').",
    )

    backend: str | None = Field(
        default=None,
        description="Ibis backend name (e.g., 'clickhouse', 'postgres', 'duckdb').",
        json_schema_extra={"mkdocs_metaxy_hide": True},
    )

    connection_params: dict[str, Any] | None = Field(
        default=None,
        description="Backend-specific connection parameters.",
    )

    table_prefix: str | None = Field(
        default=None,
        description="Optional prefix for all table names.",
    )

    auto_create_tables: bool | None = Field(
        default=None,
        description="If True, create tables on open. For development/testing only.",
    )
