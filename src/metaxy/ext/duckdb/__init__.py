"""DuckDB metadata store extension."""

from metaxy.ext.duckdb.engine import DuckDBEngine, ExtensionSpec
from metaxy.ext.duckdb.handlers.delta import DuckDBDeltaReader
from metaxy.ext.duckdb.handlers.ducklake import DuckDBDuckLakeHandler, DuckDBPyConnection, DuckLakeAttachmentManager
from metaxy.ext.duckdb.handlers.lance import DuckDBLanceHandler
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
    "DuckDBDeltaReader",
    "DuckDBDuckLakeHandler",
    "DuckDBEngine",
    "DuckDBLanceHandler",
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
