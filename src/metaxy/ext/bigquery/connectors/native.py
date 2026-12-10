"""BigQuery-specific table connector."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, cast

import narwhals as nw

from metaxy._decorators import public
from metaxy.ext.ibis.connectors.native import IbisTableConnector
from metaxy.metadata_store.table_ref import SQLTableRef
from metaxy.models.feature_spec import Partition

if TYPE_CHECKING:
    import ibis.backends.bigquery
    from ibis.backends.sql import SQLBackend
    from ibis.expr.schema import Schema


@public
class BigQueryTableConnector(IbisTableConnector):
    """Creates BigQuery tables partitioned by a date or timestamp column.

    BigQuery partitions a table by one expression, so a feature can have at most one partition.
    """

    def _filter_candidate_groups(
        self, history: nw.LazyFrame[Any], predicate: nw.Expr, group_columns: list[str]
    ) -> nw.LazyFrame[Any]:
        import ibis.expr.datatypes as dt

        rows = history.to_native()
        scalar_types = (
            dt.Boolean,
            dt.Integer,
            dt.Floating,
            dt.Decimal,
            dt.String,
            dt.Binary,
            dt.Date,
            dt.Time,
            dt.Timestamp,
        )
        # BigQuery's null-safe equality only accepts comparable scalar values.
        if not all(isinstance(rows.schema()[col], scalar_types) for col in group_columns):
            return history

        # Distinct keys avoid duplicating history rows. An explicit join avoids a correlated EXISTS.
        keys = history.filter(predicate).select(group_columns).to_native().distinct()
        return nw.from_native(
            rows.inner_join(keys, [rows[col].identical_to(keys[col]) for col in group_columns]).select(rows)
        )

    def create_table(
        self,
        conn: SQLBackend,
        table_ref: SQLTableRef,
        obj: Any,
        *,
        partitions: Sequence[Partition] | None = None,
    ) -> None:
        """Create the table with `PARTITION BY` on `partitions`, before any rows are written."""
        if not partitions:
            super().create_table(conn, table_ref, obj, partitions=partitions)
            return

        import ibis
        import sqlglot as sg

        # Ibis quotes the `partition_by` expression as an identifier, so partitioned tables need custom DDL.
        bigquery = cast("ibis.backends.bigquery.Backend", conn)
        schema = obj.schema() if isinstance(obj, ibis.Table) else ibis.Schema.from_pyarrow(obj.schema)
        key = _bigquery_partition_key(partitions, schema)
        columns = ", ".join(column.sql("bigquery") for column in schema.to_sqlglot_column_defs("bigquery"))
        # `raw_sql` has no default dataset, so the table name is qualified with the connection's dataset.
        database = table_ref.database or f"{bigquery.current_catalog}.{bigquery.current_database}"
        parts = (*database.split("."), table_ref.table_name)
        table = ".".join(sg.to_identifier(part, quoted=True).sql("bigquery") for part in parts)
        bigquery.raw_sql(f"CREATE TABLE {table} ({columns}) PARTITION BY {key}")
        bigquery.insert(table_ref.table_name, obj=obj, database=table_ref.database)


def _bigquery_partition_key(partitions: Sequence[Partition], schema: Schema) -> str:
    """The BigQuery partition expression of the only partition in `partitions`."""
    import ibis.expr.datatypes as dt
    import sqlglot as sg

    if len(partitions) != 1:
        raise ValueError(f"BigQuery tables support one partition, got {[p.name for p in partitions]}.")
    [partition] = partitions
    dtype = schema[partition.column]
    column = sg.to_identifier(partition.column, quoted=True).sql("bigquery")
    unit = partition.transform.upper()
    if dtype.is_date() and partition.transform in ("identity", "day"):
        return column
    if dtype.is_date() and partition.transform in ("month", "year"):
        return f"DATE_TRUNC({column}, {unit})"
    if isinstance(dtype, dt.Timestamp) and partition.transform != "identity":
        function = "TIMESTAMP_TRUNC" if dtype.timezone else "DATETIME_TRUNC"
        return f"{function}({column}, {unit})"
    raise ValueError(
        f"BigQuery cannot partition by the {partition.transform} of column {partition.column!r} of type {dtype}. "
        "Use a date or timestamp column."
    )
