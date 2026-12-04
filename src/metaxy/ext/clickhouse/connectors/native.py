"""ClickHouse-specific table connector for Map/Struct and JSON type transforms."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, cast

from metaxy._decorators import public
from metaxy.ext.ibis.connectors.native import IbisTableConnector
from metaxy.metadata_store.table_ref import SQLTableIdentifier
from metaxy.models.feature_spec import Partition

if TYPE_CHECKING:
    import ibis
    import ibis.backends.clickhouse
    from ibis.backends.sql import SQLBackend


@public
class ClickHouseTableConnector(IbisTableConnector):
    """Handles ClickHouse-specific JSON type transforms.

    On read, casts JSON columns to String for PyArrow compatibility. Map columns
    are left as-is and collected to Polars `Map` by `collect_to_polars`.
    """

    @staticmethod
    def is_table_not_found_error(e: Exception) -> bool:
        import ibis.common.exceptions

        if isinstance(e, ibis.common.exceptions.TableNotFound):
            return True
        try:
            from clickhouse_connect.driver.exceptions import DatabaseError
        except ImportError:
            return False
        return isinstance(e, DatabaseError) and "UNKNOWN_TABLE" in str(e)

    def create_table(
        self,
        conn: SQLBackend,
        table_id: SQLTableIdentifier,
        obj: Any,
        *,
        partitions: Sequence[Partition] | None = None,
    ) -> None:
        """Create a MergeTree table with `PARTITION BY` on `partitions`, before any rows are written."""
        if not partitions:
            super().create_table(conn, table_id, obj, partitions=partitions)
            return

        import ibis
        import sqlglot as sg

        # Ibis quotes `PARTITION BY` items as identifiers, so transforms such as `toDate(ts)` need custom DDL.
        schema = obj.schema() if isinstance(obj, ibis.Table) else ibis.Schema.from_pyarrow(obj.schema)
        columns = ", ".join(column.sql("clickhouse") for column in schema.to_sqlglot_column_defs("clickhouse"))
        table = ".".join(sg.to_identifier(part, quoted=True).sql("clickhouse") for part in table_id.table_parts())
        keys = [_clickhouse_partition_key(partition) for partition in partitions]
        # A single key without a tuple, so that every ClickHouse version reports the same `partition_key`.
        partition_by = keys[0] if len(keys) == 1 else f"({', '.join(keys)})"
        cast("ibis.backends.clickhouse.Backend", conn).raw_sql(
            f"CREATE TABLE {table} ({columns}) ENGINE = MergeTree PARTITION BY {partition_by} ORDER BY tuple() "
            # Columns inferred from the written frame are nullable.
            "SETTINGS allow_nullable_key = 1"
        )
        conn.insert(table_id.table_name, obj=obj, database=table_id.database)

    # --- transform hooks -----------------------------------------------------

    def transform_after_read(
        self,
        conn: SQLBackend,
        table: ibis.Table,
        table_id: SQLTableIdentifier,
    ) -> ibis.Table:
        """Cast JSON columns to String for PyArrow compatibility."""
        import ibis.expr.datatypes as dt

        schema = table.schema()
        mutations: dict[str, Any] = {}

        for col_name, dtype in schema.items():
            if isinstance(dtype, dt.JSON):
                mutations[col_name] = table[col_name].cast("string")

        if not mutations:
            return table

        return table.mutate(**mutations)

    def ibis_type_to_polars(self, ibis_type: Any) -> Any:
        """Convert an Ibis data type to Polars, mapping ``Map(K, V)`` to ``List(Struct{key, value})``."""
        import ibis.expr.datatypes as dt
        import polars as pl

        if isinstance(ibis_type, dt.Map):
            key_pl = self.ibis_type_to_polars(ibis_type.key_type)
            value_pl = self.ibis_type_to_polars(ibis_type.value_type)
            return pl.List(pl.Struct({"key": key_pl, "value": value_pl}))

        return super().ibis_type_to_polars(ibis_type)


_CLICKHOUSE_TRANSFORMS = {"year": "toYear", "month": "toYYYYMM", "day": "toDate", "hour": "toStartOfHour"}


def _clickhouse_partition_key(partition: Partition) -> str:
    """The ClickHouse partition key of `partition`: its quoted column, wrapped in the transform function."""
    import sqlglot as sg

    column = sg.to_identifier(partition.column, quoted=True).sql("clickhouse")
    return column if partition.transform == "identity" else f"{_CLICKHOUSE_TRANSFORMS[partition.transform]}({column})"
