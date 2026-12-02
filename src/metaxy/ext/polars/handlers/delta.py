"""Delta Lake storage implemented with delta-rs."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import narwhals as nw
import polars as pl
from narwhals.typing import Frame

from metaxy._decorators import public
from metaxy.ext.delta import DeltaStorageConfig, DeltaTableIdentifier
from metaxy.metadata_store.io_handler import IOHandler
from metaxy.metadata_store.storage_config import StorageConfig
from metaxy.models.feature_spec import Partition
from metaxy.utils import collect_to_polars


@public
class PolarsDeltaHandler(IOHandler[None, DeltaTableIdentifier]):
    """Reads and writes Delta Lake tables with delta-rs and Polars."""

    def can_handle(self, storage_config: StorageConfig) -> bool:
        return isinstance(storage_config, DeltaStorageConfig)

    def read(
        self,
        conn: None,  # noqa: ARG002
        table_id: DeltaTableIdentifier,
        *,
        filters: Sequence[nw.Expr] | None = None,
        columns: Sequence[str] | None = None,
    ) -> nw.LazyFrame[Any] | None:
        if not self.has_table(None, table_id):
            return None
        lazy = nw.from_native(pl.scan_delta(str(table_id.uri), storage_options=table_id.storage_options or None))
        if filters:
            lazy = lazy.filter(*filters)
        if columns is not None:
            lazy = lazy.select(columns)
        return lazy

    def write(
        self,
        conn: None,  # noqa: ARG002
        table_id: DeltaTableIdentifier,
        df: Frame,
        *,
        auto_create_tables: bool,  # noqa: ARG002
        partitions: Sequence[Partition] | None = None,
    ) -> None:
        import deltalake

        if partitions and (transformed := [p.name for p in partitions if p.transform != "identity"]):
            raise ValueError(f"Delta Lake tables support only identity partitions, got transforms for {transformed}.")
        # delta-rs does not support Polars Enum columns
        frame = collect_to_polars(df).with_columns(pl.selectors.by_dtype(pl.Enum).cast(pl.Utf8))
        options: dict[str, Any] = {
            "mode": "append",
            "schema_mode": "merge",
            "storage_options": table_id.storage_options or None,
            "partition_by": [p.column for p in partitions] if partitions else None,
            **table_id.write_options,
        }
        deltalake.write_deltalake(
            str(table_id.uri),
            frame.to_arrow(),
            mode=options.pop("mode"),
            **options,
        )

    def has_table(
        self,
        conn: None,  # noqa: ARG002
        table_id: DeltaTableIdentifier,
    ) -> bool:
        # `deltalake.DeltaTable.is_deltatable()` sometimes hangs when called from several threads,
        # so existence is checked by opening the table instead.
        from deltalake.exceptions import TableNotFoundError

        try:
            self._open_table(table_id, without_files=True)
        except TableNotFoundError:
            return False
        return True

    def drop(
        self,
        conn: None,  # noqa: ARG002
        table_id: DeltaTableIdentifier,
    ) -> None:
        if self.has_table(None, table_id):
            self._open_table(table_id, without_files=True).delete()

    def delete(
        self,
        conn: None,
        table_id: DeltaTableIdentifier,
        filters: Sequence[nw.Expr] | None,
    ) -> None:
        """Hard-delete rows with the native Delta `DELETE` operation.

        Note:
            Ibis (`ibis-framework`) converts the Narwhals filters to SQL. It is included in the `delta` extras.
        """
        lazy = self.read(conn, table_id)
        if lazy is None:
            return
        if not filters:
            self._open_table(table_id).delete()
            return

        from metaxy.metadata_store.utils import narwhals_expr_to_sql_predicate

        predicate = narwhals_expr_to_sql_predicate(filters, lazy.collect_schema(), dialect="datafusion")
        self._open_table(table_id).delete(predicate=predicate)

    def get_store_metadata(self, table_id: DeltaTableIdentifier) -> dict[str, Any]:
        return {"uri": str(table_id.uri)}

    def _open_table(self, table_id: DeltaTableIdentifier, *, without_files: bool = False) -> Any:
        import deltalake

        return deltalake.DeltaTable(
            str(table_id.uri), storage_options=table_id.storage_options or None, without_files=without_files
        )
