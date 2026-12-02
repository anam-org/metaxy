"""ClickHouse Delta Lake handler — reads and writes Delta tables in S3 with ClickHouse's `deltaLake` table function."""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, cast
from urllib.parse import urlsplit

import narwhals as nw
from narwhals.typing import Frame

from metaxy._decorators import experimental, public
from metaxy.ext.delta import DeltaStorageConfig, DeltaTableIdentifier
from metaxy.ext.ibis.handlers.native import IbisTableHandler
from metaxy.metadata_store.io_handler import IOHandler
from metaxy.metadata_store.storage_config import StorageConfig
from metaxy.metadata_store.types import AccessMode
from metaxy.models.constants import METAXY_DATA_VERSION_BY_FIELD, METAXY_PROVENANCE_BY_FIELD
from metaxy.models.feature_spec import Partition

if TYPE_CHECKING:
    import ibis
    import pyarrow as pa
    from ibis.backends.clickhouse import Backend as ClickHouseBackend

# The first ClickHouse version with the `allow_delta_lake_writes` setting.
_MIN_CLICKHOUSE_VERSION = (26, 7)
_MAP_COLUMNS = {METAXY_PROVENANCE_BY_FIELD, METAXY_DATA_VERSION_BY_FIELD}


def _sql_literal(value: str) -> str:
    return "'" + value.replace("\\", "\\\\").replace("'", "\\'") + "'"


def _storage_option(options: dict[str, Any], *names: str) -> str | None:
    """The first of `names` in the delta-rs `options`, whose keys are case-insensitive."""
    lowered = {key.lower(): value for key, value in options.items()}
    return next((str(lowered[name]) for name in names if name in lowered), None)


@public
@experimental
class ClickHouseDeltaHandler(IOHandler["ClickHouseBackend", DeltaTableIdentifier]):
    """Reads and writes Delta Lake tables in S3 through a ClickHouse connection.

    ClickHouse reads the tables with its [`deltaLake`](https://clickhouse.com/docs/sql-reference/table-functions/deltalake)
    table function and writes every row to them, so versioning runs in ClickHouse. The ClickHouse server reaches the
    tables at the `AWS_ENDPOINT_URL` storage option, or at AWS S3 if it is not set.
    Requires ClickHouse 26.7 or later and the `delta` extras.

    Example:
        ```py
        import metaxy as mx
        from metaxy.ext.clickhouse import ClickHouseEngine
        from metaxy.ext.delta import DeltaStorageConfig

        store = mx.MetadataStore(
            engine=ClickHouseEngine("clickhouse://localhost:8443/default"),
            storage=DeltaStorageConfig(
                location="s3://my-bucket/metaxy",
                storage_options={"AWS_ENDPOINT_URL": "http://minio:9000"},
            ),
        )
        ```

    !!! warning "Beta writes"
        Writes use the Delta Lake writer of ClickHouse, which ClickHouse marks as beta. ClickHouse cannot add columns
        to a Delta Lake table, so writing metadata with new columns to an existing table raises an error.

    !!! warning "The Python process also accesses the object store"
        ClickHouse cannot create Delta Lake tables or delete their rows. Metaxy does these operations with
        [delta-rs](https://delta-io.github.io/delta-rs/) in the Python process, with the same storage options. So both
        the ClickHouse server and the Python process need network access and credentials for the object store.
    """

    def can_handle(self, storage_config: StorageConfig) -> bool:
        return isinstance(storage_config, DeltaStorageConfig)

    def on_open(self, conn: ClickHouseBackend, mode: AccessMode, storage_config: StorageConfig) -> None:  # noqa: ARG002
        assert isinstance(storage_config, DeltaStorageConfig)
        if urlsplit(storage_config.location).scheme not in {"s3", "s3a"}:
            raise ValueError(
                f"ClickHouse can only read Delta Lake tables in S3, got location {storage_config.display()!r}."
            )
        version = tuple(int(part) for part in str(conn.version).split(".")[:2])
        if version < _MIN_CLICKHOUSE_VERSION:
            raise RuntimeError(f"Delta Lake storage requires ClickHouse 26.7 or later, got ClickHouse {conn.version}.")

    def table_function(self, table_id: DeltaTableIdentifier) -> str:
        """The `deltaLake` table function call that reads and writes `table_id`."""
        options = table_id.storage_options
        location = urlsplit(str(table_id.uri))
        endpoint = _storage_option(options, "aws_endpoint_url", "aws_endpoint", "endpoint_url", "endpoint")
        url = (
            f"{endpoint.rstrip('/')}/{location.netloc}{location.path}/"
            if endpoint
            else f"https://{location.netloc}.s3.amazonaws.com{location.path}/"
        )
        args = [_sql_literal(url)]
        key_id = _storage_option(options, "aws_access_key_id", "access_key_id")
        secret = _storage_option(options, "aws_secret_access_key", "secret_access_key")
        if key_id is not None and secret is not None:
            args += [_sql_literal(key_id), _sql_literal(secret)]
        return f"deltaLake({', '.join(args)})"

    def read(
        self,
        conn: ClickHouseBackend,
        table_id: DeltaTableIdentifier,
        *,
        filters: Sequence[nw.Expr] | None = None,
        columns: Sequence[str] | None = None,
    ) -> nw.LazyFrame[Any] | None:
        if not self.has_table(conn, table_id):
            return None
        import ibis.expr.datatypes as dt
        import pyarrow as pa

        table = conn.sql(f"SELECT * FROM {self.table_function(table_id)}")
        # ClickHouse reads Delta `timestamp` columns, which are in UTC, without their time zone.
        utc_columns = [
            field.name
            for field in self._delta_schema(table_id)
            if pa.types.is_timestamp(field.type) and field.type.tz is not None and field.name in table.columns
        ]
        if utc_columns:
            table = table.mutate(
                **{column: table[column].cast(dt.Timestamp(timezone="UTC", scale=6)) for column in utc_columns}
            )
        frame = nw.from_native(table, eager_only=False)
        if not isinstance(frame, nw.LazyFrame):
            raise TypeError(f"Expected a Narwhals LazyFrame from the Ibis table, got {type(frame)}")
        lazy: nw.LazyFrame[Any] = frame
        if filters:
            lazy = lazy.filter(*filters)
        if columns is not None:
            lazy = lazy.select(columns)
        return lazy

    def write(
        self,
        conn: ClickHouseBackend,
        table_id: DeltaTableIdentifier,
        df: Frame,
        *,
        auto_create_tables: bool,  # noqa: ARG002
        partitions: Sequence[Partition] | None = None,
    ) -> None:
        """Append `df` to the table with ClickHouse. Rows of a local frame are uploaded to ClickHouse first."""
        upload_table = None
        if df.implementation == nw.Implementation.IBIS:
            expr = cast("ibis.Table", IbisTableHandler._handle_ibis_map_columns(df, _MAP_COLUMNS, {}).to_native())
            schema = expr.schema().to_pyarrow()
        else:
            from metaxy.utils import collect_to_polars
            from metaxy.utils._arrow_map import convert_structs_to_maps

            rows = convert_structs_to_maps(collect_to_polars(df), columns=list(_MAP_COLUMNS)).to_arrow()
            schema = rows.schema
            upload_table = f"metaxy_delta_upload_{uuid.uuid4().hex}"
            expr = conn.create_table(upload_table, obj=rows, engine="Memory")
        try:
            if self.has_table(conn, table_id):
                new_columns = set(expr.columns) - {field.name for field in self._delta_schema(table_id)}
                if new_columns:
                    raise RuntimeError(
                        f"ClickHouse cannot add columns to the Delta Lake table {table_id.uri}, "
                        f"got new columns {sorted(new_columns)}."
                    )
            else:
                self._create_table(table_id, schema, partitions)
            columns = ", ".join(f"`{column}`" for column in expr.columns)
            conn.raw_sql(
                f"INSERT INTO TABLE FUNCTION {self.table_function(table_id)} ({columns}) "
                f"SETTINGS allow_delta_lake_writes = 1 {conn.compile(expr)}"
            )
        finally:
            if upload_table is not None:
                conn.drop_table(upload_table)

    def _create_table(
        self, table_id: DeltaTableIdentifier, schema: pa.Schema, partitions: Sequence[Partition] | None
    ) -> None:
        """Create an empty Delta table with `schema`."""
        import deltalake

        if partitions and (transformed := [p.name for p in partitions if p.transform != "identity"]):
            raise ValueError(f"Delta Lake tables support only identity partitions, got transforms for {transformed}.")
        deltalake.write_deltalake(
            str(table_id.uri),
            schema.empty_table(),
            mode="append",
            storage_options=table_id.storage_options or None,
            partition_by=[p.column for p in partitions] if partitions else None,
        )

    def has_table(self, conn: ClickHouseBackend, table_id: DeltaTableIdentifier) -> bool:  # noqa: ARG002
        from deltalake.exceptions import TableNotFoundError

        try:
            self._open_table(table_id, without_files=True)
        except TableNotFoundError:
            return False
        return True

    def drop(self, conn: ClickHouseBackend, table_id: DeltaTableIdentifier) -> None:
        if self.has_table(conn, table_id):
            self._open_table(table_id).delete()

    def delete(
        self,
        conn: ClickHouseBackend,
        table_id: DeltaTableIdentifier,
        filters: Sequence[nw.Expr] | None,
    ) -> None:
        """Hard-delete rows with the Delta `DELETE` operation of delta-rs."""
        if not self.has_table(conn, table_id):
            return
        if not filters:
            self._open_table(table_id).delete()
            return

        from metaxy.metadata_store.utils import narwhals_expr_to_sql_predicate

        schema = nw.from_native(self._delta_schema(table_id).empty_table()).schema
        predicate = narwhals_expr_to_sql_predicate(filters, schema, dialect="datafusion")
        self._open_table(table_id).delete(predicate=predicate)

    def get_store_metadata(self, table_id: DeltaTableIdentifier) -> dict[str, Any]:
        return {"uri": str(table_id.uri)}

    def _delta_schema(self, table_id: DeltaTableIdentifier) -> pa.Schema:
        import pyarrow as pa

        return pa.schema(self._open_table(table_id, without_files=True).schema().to_arrow())

    @staticmethod
    def _open_table(table_id: DeltaTableIdentifier, *, without_files: bool = False) -> Any:
        import deltalake

        return deltalake.DeltaTable(
            str(table_id.uri), storage_options=table_id.storage_options or None, without_files=without_files
        )
