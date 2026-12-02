"""DuckDB metadata store extension."""

from metaxy.ext.duckdb.engine import DuckDBEngine, ExtensionSpec
from metaxy.ext.duckdb.handlers.ducklake import (
    DuckDBCatalogConfig,
    DuckDBDuckLakeHandler,
    DuckDBPyConnection,
    DuckLakeAttachmentManager,
    DuckLakeConfig,
    DuckLakeStorageConfig,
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
from metaxy.ext.duckdb.handlers.lance import DuckDBLanceHandler

__all__ = [
    "DuckDBCatalogConfig",
    "DuckDBDuckLakeHandler",
    "DuckDBEngine",
    "DuckDBLanceHandler",
    "DuckDBPyConnection",
    "DuckLakeAttachmentManager",
    "DuckLakeConfig",
    "DuckLakeStorageConfig",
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
