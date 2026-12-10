"""LanceDB database connector — reads and writes LanceDB tables with the LanceDB client and Polars."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import narwhals as nw
from narwhals.typing import Frame

from metaxy._decorators import public
from metaxy.ext.lancedb import LanceDBStorage, LanceDBTableRef
from metaxy.metadata_store.connector import Connector
from metaxy.metadata_store.utils import is_local_path
from metaxy.models.feature_spec import Partition
from metaxy.utils import collect_to_polars


@public
class PolarsLanceDBConnector(Connector[None, LanceDBStorage, LanceDBTableRef]):
    """Reads and writes the tables of a [LanceDB](https://lancedb.github.io/lancedb/) database with Polars.

    Database connections are opened on first use and released when the engine closes. Requires the `lancedb` extras.
    """

    def __init__(self) -> None:
        self._connections: dict[str, Any] = {}

    def connection(self, database: str, connect_kwargs: dict[str, Any]) -> Any:
        """Return the LanceDB connection to `database`, opening it on first use."""
        key = json.dumps([database, connect_kwargs], sort_keys=True, default=str)
        if key not in self._connections:
            import lancedb

            if is_local_path(database):
                Path(database).mkdir(parents=True, exist_ok=True)
            self._connections[key] = lancedb.connect(database, **connect_kwargs)
        return self._connections[key]

    def _database(self, table_ref: LanceDBTableRef) -> Any:
        return self.connection(table_ref.database, table_ref.connect_kwargs)

    def on_close(self, conn: None, storage: LanceDBStorage) -> None:  # noqa: ARG002
        self._connections.clear()

    def read(
        self,
        conn: None,
        table_ref: LanceDBTableRef,
        *,
        filters: Sequence[nw.Expr] | None = None,
        columns: Sequence[str] | None = None,
    ) -> nw.LazyFrame[Any] | None:
        if not self.has_table(conn, table_ref):
            return None
        import polars as pl
        from lancedb.integrations.pyarrow import PyarrowDatasetAdapter

        table = self._database(table_ref).open_table(table_ref.table_name)
        # The adapter supports column projection but cannot translate PyArrow filter expressions.
        lazy = nw.from_native(pl.scan_pyarrow_dataset(PyarrowDatasetAdapter(table), allow_pyarrow_filter=False))
        if filters:
            lazy = lazy.filter(*filters)
        if columns is not None:
            lazy = lazy.select(columns)
        return lazy

    def write(
        self,
        conn: None,
        table_ref: LanceDBTableRef,
        df: Frame,
        *,
        auto_create_tables: bool,  # noqa: ARG002
        partitions: Sequence[Partition] | None = None,  # noqa: ARG002
    ) -> None:
        df_polars = collect_to_polars(df)
        if self.has_table(conn, table_ref):
            self._database(table_ref).open_table(table_ref.table_name).add(df_polars)
        else:
            self._database(table_ref).create_table(table_ref.table_name, data=df_polars)

    def has_table(
        self,
        conn: None,  # noqa: ARG002
        table_ref: LanceDBTableRef,
    ) -> bool:
        # Opening the table is cheaper than listing all tables, especially on object storage.
        try:
            self._database(table_ref).open_table(table_ref.table_name)
        except (ValueError, FileNotFoundError):
            return False
        return True

    def drop(
        self,
        conn: None,
        table_ref: LanceDBTableRef,
    ) -> None:
        if self.has_table(conn, table_ref):
            self._database(table_ref).drop_table(table_ref.table_name)

    def delete(
        self,
        conn: None,
        table_ref: LanceDBTableRef,
        filters: Sequence[nw.Expr] | None,
    ) -> None:
        lazy = self.read(conn, table_ref)
        if lazy is None:
            return
        table = self._database(table_ref).open_table(table_ref.table_name)
        if not filters:
            table.delete()
            return

        from metaxy.metadata_store.utils import narwhals_expr_to_sql_predicate, unquote_identifiers

        # LanceDB takes a single SQL `WHERE` clause with unquoted identifiers.
        table.delete(
            narwhals_expr_to_sql_predicate(
                nw.all_horizontal(list(filters), ignore_nulls=False),
                lazy.collect_schema(),
                dialect="datafusion",
                extra_transforms=unquote_identifiers(),
            )
        )
