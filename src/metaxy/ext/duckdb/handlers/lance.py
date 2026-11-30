"""DuckDB Lance storage handler — reads and writes Lance datasets through DuckDB's `lance` extension."""

from __future__ import annotations

import hashlib
import warnings
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import narwhals as nw
from narwhals.typing import Frame

from metaxy._decorators import public
from metaxy.ext.duckdb.engine import DuckDBHandler, ExtensionSpec
from metaxy.ext.ibis.engine import IbisSQLHandler
from metaxy.ext.lance import LanceStorageConfig, LanceTableIdentifier
from metaxy.metadata_store.io_handler import IOHandler
from metaxy.metadata_store.storage_config import StorageConfig
from metaxy.metadata_store.table_ref import SQLTableIdentifier
from metaxy.metadata_store.types import AccessMode
from metaxy.models.feature_spec import Partition

if TYPE_CHECKING:
    from ibis.backends.duckdb import Backend as DuckDBBackend


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()[:12]


def _catalog_name(location: str) -> str:
    """Name of the DuckDB catalog that the Lance directory at `location` is attached as."""
    return f"lance_{_digest(location)}"


def _sql_literal(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def _sql_table(table_id: LanceTableIdentifier) -> SQLTableIdentifier:
    return SQLTableIdentifier(table_name=table_id.table_name, database=f"{_catalog_name(table_id.database)}.main")


@public
class DuckDBLanceHandler(DuckDBHandler, IOHandler["DuckDBBackend", LanceTableIdentifier]):
    """Reads and writes Lance datasets with SQL through DuckDB's `lance` extension.

    The directory of each storage is attached to the DuckDB connection as a Lance namespace, so every dataset in it
    is a table that DuckDB writes and drops. Datasets are read through a temporary view over `__lance_scan`,
    because the `lance` extension cannot plan queries that inline the same attached table twice. Rows are deleted by
    overwriting the dataset with the remaining rows, because `DELETE` on attached Lance tables is unreliable.
    """

    def __init__(self) -> None:
        self._sql = IbisSQLHandler()

    def can_handle(self, storage_config: StorageConfig) -> bool:
        return isinstance(storage_config, LanceStorageConfig)

    def required_extensions(self, storage_config: StorageConfig) -> list[ExtensionSpec]:  # noqa: ARG002
        return [ExtensionSpec(name="lance", repository="core")]

    def on_open(self, conn: DuckDBBackend, mode: AccessMode, storage_config: StorageConfig) -> None:
        super().on_open(conn, mode, storage_config)
        assert isinstance(storage_config, LanceStorageConfig)
        conn.con.execute(
            f"ATTACH IF NOT EXISTS {_sql_literal(storage_config.location)} "
            f"AS {_catalog_name(storage_config.location)} (TYPE LANCE)"
        )

    def read(
        self,
        conn: DuckDBBackend,
        table_id: LanceTableIdentifier,
        *,
        filters: Sequence[nw.Expr] | None = None,
        columns: Sequence[str] | None = None,
    ) -> nw.LazyFrame[Any] | None:
        if not self.has_feature(conn, table_id):
            return None
        view_name = f"lance_scan_{_digest(table_id.uri)}"
        conn.con.execute(
            f"CREATE OR REPLACE TEMP VIEW {view_name} AS SELECT * FROM __lance_scan({_sql_literal(table_id.uri)})"
        )
        return self._sql.read(conn, SQLTableIdentifier(view_name), filters=filters, columns=columns)

    def write(
        self,
        conn: DuckDBBackend,
        table_id: LanceTableIdentifier,
        df: Frame,
        *,
        auto_create_tables: bool,  # noqa: ARG002
        partitions: Sequence[Partition] | None = None,
    ) -> None:
        # Lance datasets are created on write, like Delta tables.
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="AUTO_CREATE_TABLES", category=UserWarning)
            self._sql.write(conn, _sql_table(table_id), df, auto_create_tables=True, partitions=partitions)

    def has_feature(self, conn: DuckDBBackend, table_id: LanceTableIdentifier) -> bool:
        return self._sql.has_feature(conn, _sql_table(table_id))

    def drop(self, conn: DuckDBBackend, table_id: LanceTableIdentifier) -> None:
        self._sql.drop(conn, _sql_table(table_id))

    def delete(
        self,
        conn: DuckDBBackend,
        table_id: LanceTableIdentifier,
        filters: Sequence[nw.Expr] | None,
        *,
        with_feature_history: bool,  # noqa: ARG002
    ) -> None:
        if not self.has_feature(conn, table_id):
            return
        predicate = self._sql.filters_to_sql_predicate(conn, _sql_table(table_id), filters) if filters else "true"
        uri = _sql_literal(table_id.uri)
        conn.con.execute(
            f"COPY (SELECT * FROM __lance_scan({uri}) WHERE ({predicate}) IS NOT TRUE) "
            f"TO {uri} (FORMAT LANCE, mode 'overwrite')"
        )

    def get_store_metadata(self, table_id: LanceTableIdentifier) -> dict[str, Any]:
        return {"uri": table_id.uri}
