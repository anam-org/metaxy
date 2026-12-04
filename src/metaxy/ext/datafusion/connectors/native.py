"""Table connector for the in-memory tables of Apache DataFusion."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import narwhals as nw

from metaxy._decorators import public
from metaxy.ext.ibis.connectors.native import IbisTableConnector

if TYPE_CHECKING:
    from ibis.backends.sql import SQLBackend

    from metaxy.metadata_store.table_ref import SQLTableIdentifier
    from metaxy.models.feature_spec import Partition


@public
class DataFusionTableConnector(IbisTableConnector):
    """SQL table connector for DataFusion's in-memory tables."""

    def create_table(
        self,
        conn: SQLBackend,
        table_id: SQLTableIdentifier,
        obj: Any,
        *,
        partitions: Sequence[Partition] | None = None,
    ) -> None:
        import ibis.expr.types

        # Ibis emits nested type casts that the DataFusion SQL parser rejects.
        if isinstance(obj, ibis.expr.types.Table) and any(dtype.is_nested() for dtype in obj.schema().types):
            obj = conn.to_pyarrow(obj)
        super().create_table(conn, table_id, obj, partitions=partitions)

    def delete(self, conn: SQLBackend, table_id: SQLTableIdentifier, filters: Sequence[nw.Expr] | None) -> None:
        """Hard-delete rows by replacing the table with the rows that do not match `filters`.

        DataFusion has no `DELETE` statement for in-memory tables.
        """
        from metaxy.metadata_store.exceptions import TableNotFoundError

        lazy = self.read(conn, table_id)
        if lazy is None:
            raise TableNotFoundError(f"Table '{table_id.qualified_name}' does not exist.")
        matches = nw.all_horizontal(*filters, ignore_nulls=False).fill_null(False) if filters else nw.lit(True)
        remaining = conn.to_pyarrow(lazy.filter(~matches).to_native())
        conn.create_table(table_id.table_name, obj=remaining, database=table_id.database, overwrite=True)
