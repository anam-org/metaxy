"""DuckDB metadata store extension."""

from metaxy.ext.duckdb.connectors.delta import DuckDBDeltaReadOnlyConnector
from metaxy.ext.duckdb.connectors.ducklake import DuckDBDuckLakeConnector, DuckDBPyConnection, DuckLakeAttachmentManager
from metaxy.ext.duckdb.connectors.lance import DuckDBLanceConnector
from metaxy.ext.duckdb.engine import DuckDBEngine, ExtensionSpec
from metaxy.ext.ducklake import (
    DuckDBCatalogConfig,
    DuckLakeConfig,
    GCSStorageConfig,
    LocalStorageConfig,
    MotherDuckCatalogConfig,
    PostgresCatalogConfig,
    R2StorageConfig,
    S3StorageConfig,
    SQLiteCatalogConfig,
    build_secret_sql,
    format_attach_options,
)

__all__ = [
    "DuckDBCatalogConfig",
    "DuckDBDeltaReadOnlyConnector",
    "DuckDBDuckLakeConnector",
    "DuckDBEngine",
    "DuckDBLanceConnector",
    "DuckDBPyConnection",
    "DuckLakeAttachmentManager",
    "DuckLakeConfig",
    "ExtensionSpec",
    "GCSStorageConfig",
    "LocalStorageConfig",
    "MotherDuckCatalogConfig",
    "PostgresCatalogConfig",
    "R2StorageConfig",
    "S3StorageConfig",
    "SQLiteCatalogConfig",
    "build_secret_sql",
    "format_attach_options",
]
