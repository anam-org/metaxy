"""DuckLake handler for the DuckDB compute engine."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from duckdb import DuckDBPyConnection  # noqa: TID253

from metaxy._decorators import public
from metaxy.ext.duckdb.engine import DuckDBHandler, ExtensionSpec
from metaxy.ext.ducklake import (
    DuckDBCatalogConfig,
    DuckLakeConfig,
    DuckLakeStorageConfig,
    MotherDuckCatalogConfig,
    PostgresCatalogConfig,
    SQLiteCatalogConfig,
    format_attach_options,
)
from metaxy.ext.ibis.handlers.native import IbisTableHandler
from metaxy.metadata_store.storage_config import StorageConfig
from metaxy.metadata_store.table_ref import SQLTableIdentifier
from metaxy.metadata_store.types import AccessMode
from metaxy.models.feature_spec import Partition

# ---------------------------------------------------------------------------
# Attachment manager
# ---------------------------------------------------------------------------


class DuckLakeAttachmentManager:
    """Responsible for configuring a DuckDB connection for DuckLake usage."""

    def __init__(self, config: DuckLakeConfig):
        self._config = config
        self._secret_suffix = config.alias

    def _build_sql_statements(self) -> list[str]:
        """Build the full list of SQL statements for DuckLake attachment (secrets + ATTACH)."""
        statements: list[str] = []

        if isinstance(self._config.catalog, MotherDuckCatalogConfig):
            return self._build_motherduck_statements(statements)

        return self._build_standard_statements(statements)

    def _build_motherduck_statements(self, statements: list[str]) -> list[str]:
        """Build SQL statements for MotherDuck-managed DuckLake.

        Fully managed MotherDuck DuckLake databases are available to any
        MotherDuck connection, so no statement is needed.  When a ``storage`` is
        provided (BYOB mode), the DuckLake database is created with a custom
        ``DATA_PATH`` and storage secrets are created ``IN MOTHERDUCK``.
        """
        assert isinstance(self._config.catalog, MotherDuckCatalogConfig)
        md = self._config.catalog
        if md.region is not None:
            statements.append(f"SET s3_region='{md.region}';")
        if self._config.storage is not None:
            storage_secret_sql, data_path_sql = self._config.storage.sql_parts(
                self._secret_suffix, secret_storage="MOTHERDUCK"
            )
            statements.append(f"CREATE DATABASE IF NOT EXISTS {md.database} (TYPE DUCKLAKE, {data_path_sql});")
            if storage_secret_sql:
                statements.append(storage_secret_sql)
        return statements

    def _build_standard_statements(self, statements: list[str]) -> list[str]:
        """Build SQL statements for self-managed DuckLake backends."""
        catalog = self._config.catalog
        assert isinstance(catalog, DuckDBCatalogConfig | SQLiteCatalogConfig | PostgresCatalogConfig)
        assert self._config.storage is not None
        metadata_secret_sql, metadata_params_sql = catalog.sql_parts(self._secret_suffix)
        storage_secret_sql, storage_params_sql = self._config.storage.sql_parts(self._secret_suffix)

        if metadata_secret_sql:
            statements.append(metadata_secret_sql)
        if storage_secret_sql:
            statements.append(storage_secret_sql)

        ducklake_secret = f"metaxy_generated_{self._secret_suffix}"
        statements.append(
            f"CREATE OR REPLACE SECRET {ducklake_secret} ("
            " TYPE DUCKLAKE,"
            f" {metadata_params_sql},"
            f" {storage_params_sql}"
            " );"
        )

        options = dict(self._config.attach_options)
        if self._config.data_inlining_row_limit is not None:
            options["data_inlining_row_limit"] = self._config.data_inlining_row_limit
        options_clause = format_attach_options(options)
        statements.append(f"ATTACH IF NOT EXISTS 'ducklake:{ducklake_secret}' AS {self._config.alias}{options_clause};")
        return statements

    def configure(self, conn: DuckDBPyConnection) -> None:
        """Execute DuckLake attachment statements on a live DuckDB connection."""
        for stmt in self._build_sql_statements():
            conn.execute(stmt)

    def preview_sql(self) -> list[str]:
        """Return the SQL statements that would be executed during configure()."""
        return self._build_sql_statements()


@public
class DuckDBDuckLakeHandler(DuckDBHandler, IbisTableHandler):
    """Storage handler for DuckLake tables accessed through a DuckDB connection.

    The DuckLake catalog of each storage is attached when the engine opens it and stays attached for the lifetime of
    the connection.
    """

    def can_handle(self, storage_config: StorageConfig) -> bool:
        return isinstance(storage_config, DuckLakeStorageConfig)

    def on_open(self, conn: Any, mode: AccessMode, storage_config: StorageConfig) -> None:
        super().on_open(conn, mode, storage_config)
        assert isinstance(storage_config, DuckLakeStorageConfig)
        DuckLakeAttachmentManager(storage_config.ducklake).configure(conn.con)

    def create_table(
        self,
        conn: Any,
        table_id: SQLTableIdentifier,
        obj: Any,
        *,
        partitions: Sequence[Partition] | None = None,
    ) -> None:
        """Create the table, partitioned by `partitions` before any rows are written."""
        if not partitions:
            super().create_table(conn, table_id, obj, partitions=partitions)
            return

        import ibis
        import sqlglot as sg

        schema = obj.schema() if isinstance(obj, ibis.Table) else ibis.Schema.from_pyarrow(obj.schema)
        conn.create_table(table_id.table_name, schema=schema, database=table_id.database)
        table = ".".join(sg.to_identifier(part, quoted=True).sql("duckdb") for part in table_id.table_parts())
        keys = ", ".join(_ducklake_partition_key(partition) for partition in partitions)
        conn.raw_sql(f"ALTER TABLE {table} SET PARTITIONED BY ({keys})")
        conn.insert(table_id.table_name, obj=obj, database=table_id.database)

    def required_extensions(self, storage_config: StorageConfig) -> list[ExtensionSpec]:
        """The base `ducklake` extension plus the extensions of the catalog and storage backends."""
        assert isinstance(storage_config, DuckLakeStorageConfig)
        config = storage_config.ducklake
        names = ["ducklake", *config.catalog.required_extensions()]
        if config.storage is not None:
            names += config.storage.required_extensions()
        return [ExtensionSpec(name=name) for name in dict.fromkeys(names)]


def _ducklake_partition_key(partition: Partition) -> str:
    """The DuckLake partition key of `partition`: its quoted column, wrapped in the transform function."""
    import sqlglot as sg

    column = sg.to_identifier(partition.column, quoted=True).sql("duckdb")
    return column if partition.transform == "identity" else f"{partition.transform}({column})"
