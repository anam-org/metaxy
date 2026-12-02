"""Table handler for the in-memory tables of Apache DataFusion."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import narwhals as nw

from metaxy._decorators import public
from metaxy.ext.ibis.handlers.native import IbisTableHandler

if TYPE_CHECKING:
    from ibis.backends.sql import SQLBackend

    from metaxy.metadata_store.table_ref import SQLTableIdentifier
    from metaxy.models.feature_spec import Partition


@public
class DataFusionTableHandler(IbisTableHandler):
    """SQL table handler for DataFusion's in-memory tables."""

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
        raise NotImplementedError(
            "DataFusion does not support hard deletion; use MetadataStore.delete(..., soft=True) instead."
        )
